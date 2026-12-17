"""Read-only exact publication regression, with explicit snapshot-ID mapping.

This is not a raw-source audit or signature verifier. Numeric CSV fields are
compared exactly as serialized, not rounded or silently coerced to floats.
"""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
import csv
import json
from pathlib import Path
import re
import sqlite3
import sys
import xml.etree.ElementTree as ET
import struct
import zlib

from PIL import Image

# Support execution by path from an arbitrary working directory.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.scripts.reproduce_publication import verify_publication

TABLES = ('sources','runs','epochs','quality')
SNAPSHOT = 'snapshot'


def normalized_csv(path: Path, snapshot: str):
    with path.open(encoding='utf8',newline='') as stream:
        reader=csv.reader(stream)
        header=next(reader,[])
        if not header or len(header)!=len(set(header)):
            raise ValueError(f'Invalid CSV header: {path}')
        rows=[]
        index=header.index(SNAPSHOT) if SNAPSHOT in header else None
        for row in reader:
            if len(row)!=len(header):raise ValueError(f'Ragged CSV: {path}')
            if index is not None:
                if row[index]!=snapshot:raise ValueError(f'Unexpected CSV snapshot: {path}')
                row[index]='<verified snapshot>'
            rows.append(row)
    return header,rows


def classify_csv(left: Path, right: Path, left_digest: str, right_digest: str,
                 left_snapshot: str, right_snapshot: str) -> str:
    # Even byte-identical CSVs must carry the correct snapshot for each side.
    with left.open(encoding='utf8',newline='') as stream:
        left_header=next(csv.reader(stream),[])
    with right.open(encoding='utf8',newline='') as stream:
        right_header=next(csv.reader(stream),[])
    if left_header!=right_header:
        return 'different'
    if SNAPSHOT in left_header:
        if normalized_csv(left,left_snapshot)!=normalized_csv(right,right_snapshot):
            return 'different'
        return 'identical' if left_digest==right_digest else 'snapshot_only'
    return 'identical' if left_digest==right_digest else 'different'


def normalized_svg(path: Path) -> bytes:
    root=ET.fromstring(path.read_bytes())
    ids=[e.attrib['id'] for e in root.iter() if 'id' in e.attrib]
    if len(ids)!=len(set(ids)):raise ValueError(f'Duplicate SVG id: {path}')
    mapping={value:f'normalized-{i}' for i,value in enumerate(ids)}
    for element in root.iter():
        if element.tag=='{http://purl.org/dc/elements/1.1/}date':
            element.text='<generation date>'
        for key,value in list(element.attrib.items()):
            if key=='id':element.attrib[key]=mapping[value]
            elif key in ('href','{http://www.w3.org/1999/xlink}href') and value.startswith('#'):
                element.attrib[key]='#'+mapping.get(value[1:],value[1:])
            else:
                # Only ID references in url(...), not literal CSS colors.
                element.attrib[key]=re.sub(r'url\(#([^\)]+)\)',lambda m:'url(#'+mapping.get(m[1],m[1])+')',value)
    return ET.tostring(root,encoding='utf8')


def png_non_image_chunks(path: Path) -> list[tuple[bytes, bytes]]:
    """Keep every non-IDAT chunk byte-for-byte, including color and text metadata.

    Check CRCs and the end marker; only the compression and division of the
    contiguous IDAT stream may differ. This is intentionally conservative.
    """
    chunks = []
    seen_idat = False
    ended_idat = False
    with path.open('rb') as stream:
        if stream.read(8) != b'\x89PNG\r\n\x1a\n':
            raise ValueError(f'Invalid PNG signature: {path}')
        while True:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError(f'Truncated PNG: {path}')
            length, kind = struct.unpack('>I4s', header)
            # Never request an unbounded allocation from an invalid chunk header.
            if length > path.stat().st_size - stream.tell() - 4:
                raise ValueError(f'Truncated PNG chunk: {path}')
            data = stream.read(length)
            crc = stream.read(4)
            if len(crc) != 4 or struct.unpack('>I', crc)[0] != zlib.crc32(data, zlib.crc32(kind)):
                raise ValueError(f'Invalid PNG CRC: {path}')
            if kind == b'IDAT':
                if ended_idat:
                    raise ValueError(f'Noncontiguous PNG IDAT: {path}')
                seen_idat = True
            else:
                chunks.append((kind, data))
                ended_idat = seen_idat
            if kind == b'IEND':
                if length or not seen_idat or stream.read(1):
                    raise ValueError(f'Invalid PNG ending: {path}')
                break
    return chunks


def compare_png_encoding(left: Path, right: Path) -> dict:
    """Accept only exact RGB/RGBA samples and unchanged non-IDAT chunks."""
    chunks_left = png_non_image_chunks(left)
    chunks_right = png_non_image_chunks(right)
    with Image.open(left) as a, Image.open(right) as b:
        supported = all(image.format == 'PNG' and image.n_frames == 1 and
                        image.mode in ('RGB', 'RGBA') for image in (a, b))
        same_geometry = a.size == b.size and a.mode == b.mode
        # Pillow can downconvert 16-bit RGB to 8-bit RGB. Reject that case.
        ihdrs = [chunks[0][1] for chunks in (chunks_left, chunks_right)
                 if chunks and chunks[0][0] == b'IHDR']
        supported = supported and len(ihdrs) == 2 and all(
            len(h) == 13 and h[8] == 8 and h[9] in (2, 6) for h in ihdrs)
        pixels_equal = supported and same_geometry and a.tobytes() == b.tobytes()
        metadata_equal = chunks_left == chunks_right
        return {'supported': supported, 'reference_size': list(a.size),
                'candidate_size': list(b.size), 'reference_mode': a.mode,
                'candidate_mode': b.mode, 'pixels_equal': pixels_equal,
                'non_idat_chunks_equal': metadata_equal,
                'encoding_only': pixels_equal and metadata_equal}


def database_comparison(left: Path,right: Path) -> dict:
    with closing(sqlite3.connect(left.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        conn.execute('ATTACH DATABASE ? AS candidate',(right.resolve().as_uri()+'?mode=ro',))
        conn.execute('BEGIN')
        # Only known schema/table names; compare scope, not raw snapshot ID.
        scopes=lambda schema:set(conn.execute(f'SELECT dataset,panel,metric FROM {schema}.snapshots'))
        if scopes('main')!=scopes('candidate'):
            raise ValueError('Database scopes differ')
        result={}
        for table in TABLES:
            columns=lambda schema,table=table:[r[1] for r in conn.execute(f'PRAGMA {schema}.table_info({table})')]
            names=columns('main')
            if names!=columns('candidate') or SNAPSHOT not in names:
                raise ValueError(f'Database column mismatch: {table}')
            fields=','.join('x."'+n.replace('"','""')+'"' for n in names if n!=SNAPSHOT)
            # EXCEPT compares sets; row counts separately detect duplicate multiplicity.
            select=lambda schema,fields=fields,table=table:f'SELECT s.dataset,s.panel,s.metric,{fields} FROM {schema}.{table} x JOIN {schema}.snapshots s ON x.snapshot=s.snapshot'
            counts=[conn.execute(f'SELECT COUNT(*) FROM {schema}.{table}').fetchone()[0] for schema in ('main','candidate')]
            changes=[conn.execute(f'SELECT COUNT(*) FROM ({select(a)} EXCEPT {select(b)})').fetchone()[0] for a,b in [('main','candidate'),('candidate','main')]]
            result[table]={'reference_rows':counts[0],'candidate_rows':counts[1],'reference_only':changes[0],'candidate_only':changes[1],
                           'equal':counts[0]==counts[1] and changes==[0,0]}
    return result


def compare(reference: Path, candidate: Path) -> dict:
    a,b=reference.resolve(),candidate.resolve()
    # Keep stdout clean for JSON callers; verifier diagnostics go to stderr.
    with redirect_stdout(sys.stderr):
        ma,mb=verify_publication(a),verify_publication(b)
    keys=('scope','expected_panel_sha256','supplementary','limitations')
    if any(ma.get(k)!=mb.get(k) for k in keys):raise ValueError('Incompatible publication scope or definitions')
    if set(ma['files'])!=set(mb['files']):raise ValueError('Publication artifact sets differ')
    csv_counts={'identical':0,'snapshot_only':0,'different':[]}
    figures={'png_identical':0,'png_different':[],'png_encoding_only':[],
             'png_changed_or_unverified':[], 'png_details':{},
             'svg_normalized_equal':0,'svg_different':[]}
    for name in sorted(ma['files']):
        path=Path(name);x=a/path;y=b/path
        if path.suffix=='.csv':
            status=classify_csv(x,y,ma['files'][name],mb['files'][name],
                                ma['snapshots'][path.parts[0]],mb['snapshots'][path.parts[0]])
            if status=='different':csv_counts['different'].append(name)
            else:csv_counts[status]+=1
        elif path.suffix=='.png':
            if ma['files'][name]==mb['files'][name]:figures['png_identical']+=1
            else:
                figures['png_different'].append(name)
                details = compare_png_encoding(x, y)
                figures['png_details'][name] = details
                key = 'png_encoding_only' if details['encoding_only'] else 'png_changed_or_unverified'
                figures[key].append(name)
        elif path.suffix=='.svg':
            if normalized_svg(x)==normalized_svg(y):figures['svg_normalized_equal']+=1
            else:figures['svg_different'].append(name)
    tables=database_comparison(a/'panel.sqlite',b/'panel.sqlite')
    # Compare remaining managed artifacts that are not intentionally environment-dependent.
    other=[name for name in ma['files'] if Path(name).suffix not in ('.csv','.png','.svg','.sqlite','.log')
           and Path(name).name!='MANIFEST.json' and ma['files'][name]!=mb['files'][name]]
    return {'scope':ma['scope'],'reference_derivation':ma['derivation'],'candidate_derivation':mb['derivation'],
            'reference_environment':ma['environment'],'candidate_environment':mb['environment'],
            'verified_artifacts_each':len(ma['files']),'csv':csv_counts,'figures':figures,'tables':tables,
            'other_different':other,'numeric_regression_pass':not csv_counts['different'] and all(t['equal'] for t in tables.values()),
            'figures_pass':not figures['png_different'] and not figures['svg_different'],
            'figures_lossless_pass':not figures['png_changed_or_unverified'] and not figures['svg_different'],
            'other_pass':not other}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--require-figures',action='store_true')
    parser.add_argument('--allow-png-reencoding', action='store_true',
                        help='Allow only identical decoded 8-bit RGB/RGBA pixels and all non-IDAT chunks')
    args=parser.parse_args(argv)
    destination=args.out.resolve()
    if any(destination.is_relative_to(p.resolve()) for p in (args.reference,args.candidate)):
        parser.error('Write the comparison outside both verified artifact directories')
    result=compare(args.reference,args.candidate)
    result['figure_policy'] = 'lossless_png_encoding' if args.allow_png_reencoding else 'byte_exact_png'
    result['figure_policy_pass'] = result['figures_lossless_pass' if args.allow_png_reencoding else 'figures_pass']
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result,indent=2))
    return 0 if result['numeric_regression_pass'] and result['other_pass'] and (not args.require_figures or result['figure_policy_pass']) else 1


if __name__=='__main__':
    raise SystemExit(main())
