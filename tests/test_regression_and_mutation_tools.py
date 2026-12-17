"""Tests for the regression checker and the mutation runner's classification."""
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from tools import compare_publications as compare, quality_mutations as mutate


def test_csv_snapshot_normalization_only_removes_declared_id(tmp_path):
    p=tmp_path/'a.csv';q=tmp_path/'b.csv'
    p.write_text('snapshot,model,avg\na,m,0.7\n',encoding='utf8')
    q.write_text('snapshot,model,avg\nb,m,0.7\n',encoding='utf8')
    assert compare.normalized_csv(p,'a')==compare.normalized_csv(q,'b')
    assert compare.classify_csv(p,q,'hash-a','hash-b','a','b')=='snapshot_only'
    with pytest.raises(ValueError,match='Unexpected CSV snapshot'):
        compare.classify_csv(p,p,'same','same','a','b')
    q.write_text('snapshot,model,avg\nb,m,0.7001\n',encoding='utf8')
    assert compare.normalized_csv(p,'a')!=compare.normalized_csv(q,'b')
    with pytest.raises(ValueError,match='Unexpected CSV snapshot'):compare.normalized_csv(q,'a')
    q.write_text('snapshot,model,avg\nb,m\n',encoding='utf8')
    with pytest.raises(ValueError,match='Ragged'):compare.normalized_csv(q,'b')


def test_svg_normalization_retains_geometry_and_colors(tmp_path):
    template='''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:dc="http://purl.org/dc/elements/1.1/"><metadata><dc:date>{date}</dc:date></metadata><defs><path id="{id}" d="M0 {y}"/></defs><use xlink:href="#{id}" fill="{color}" clip-path="url(#{id})"/></svg>'''
    a,b=tmp_path/'a.svg',tmp_path/'b.svg'
    def write(p,id,date,y='0',color='#abc'):
        p.write_text(template.format(id=id,date=date,y=y,color=color),encoding='utf8')
    write(a,'abc','one');write(b,'zzz','two')
    assert compare.normalized_svg(a)==compare.normalized_svg(b)
    write(b,'zzz','two',y='1');assert compare.normalized_svg(a)!=compare.normalized_svg(b)
    write(b,'zzz','two',color='#def');assert compare.normalized_svg(a)!=compare.normalized_svg(b)


def test_database_comparison_uses_scope_and_exact_values(tmp_path):
    a,b=tmp_path/'a.db',tmp_path/'b.db'
    for path,snapshot in [(a,'old'),(b,'new')]:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('create table snapshots(snapshot,dataset,panel,metric)')
            db.execute('insert into snapshots values (?,?,?,?)',(snapshot,'MNIST','publication','micro'))
            for table in compare.TABLES:
                db.execute(f'create table {table}(snapshot,value)')
                db.execute(f'insert into {table} values (?,?)',(snapshot,1))
    before=a.read_bytes(),b.read_bytes()
    assert all(t['equal'] for t in compare.database_comparison(a,b).values())
    assert before==(a.read_bytes(),b.read_bytes())
    with closing(sqlite3.connect(b)) as db, db:db.execute('update quality set value=2')
    result=compare.database_comparison(a,b)
    assert not result['quality']['equal'] and result['quality']['reference_only']==result['quality']['candidate_only']==1
    with closing(sqlite3.connect(b)) as db, db:db.execute("update snapshots set dataset='LEGO'")
    with pytest.raises(ValueError,match='scopes differ'):compare.database_comparison(a,b)


@pytest.mark.parametrize('code,element,status',[(0,'','passed'),(1,'<failure message="assertion"/>','failed'),(2,'<error message="collection"/>','error'),(0,'<skipped/>','error')])
def test_mutation_runner_does_not_count_collection_errors(tmp_path,monkeypatch,code,element,status):
    def fake_run(*args,**kwargs):
        (tmp_path/'result.xml').write_text('<testsuites><testsuite><testcase>'+element+'</testcase></testsuite></testsuites>')
        return SimpleNamespace(returncode=code,stdout='stdout',stderr='stderr')
    monkeypatch.setattr(mutate.subprocess,'run',fake_run)
    assert mutate.run_tests(tmp_path,'unused',10)[0]==status


def test_png_encoding_changes_only(tmp_path):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    left, right = tmp_path / 'left.png', tmp_path / 'right.png'
    image = Image.new('RGBA', (16, 16), (20, 40, 60, 255))
    image.save(left, compress_level=0)
    image.save(right, compress_level=9)
    assert left.read_bytes() != right.read_bytes()
    assert compare.compare_png_encoding(left, right)['encoding_only']
    # Alpha-only changes must not be hidden by RGB or bounding-box conversion.
    image.putpixel((0, 0), (20, 40, 60, 254))
    image.save(right)
    assert not compare.compare_png_encoding(left, right)['pixels_equal']
    image.putpixel((0, 0), (20, 40, 60, 255))
    info = PngInfo()
    info.add_text('Software', 'changed')
    image.save(right, pnginfo=info)
    result = compare.compare_png_encoding(left, right)
    assert result['pixels_equal'] and not result['encoding_only']
    Image.new('RGBA', (17, 16)).save(right)
    assert not compare.compare_png_encoding(left, right)['encoding_only']
    right.write_bytes(left.read_bytes()[:-2])
    with pytest.raises(ValueError, match='Truncated|CRC'):
        compare.compare_png_encoding(left, right)


def test_png_encoding_unsupported_bit_depth(tmp_path):
    from PIL import Image

    left, right = tmp_path / 'left.png', tmp_path / 'right.png'
    image = Image.new('I;16', (16, 16), 1024)
    image.save(left, compress_level=0)
    image.save(right, compress_level=9)
    assert not compare.compare_png_encoding(left, right)['encoding_only']


@pytest.mark.parametrize('allow,lossless,numeric,other,expected', [
    (False, True, True, True, 1), (True, True, True, True, 0),
    (True, False, True, True, 1), (True, True, False, True, 1),
    (True, True, True, False, 1),
])
def test_figure_cli_explicit_policy(tmp_path, monkeypatch, allow, lossless, numeric, other, expected):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(compare, 'compare', lambda *_: {
        'numeric_regression_pass': numeric, 'other_pass': other,
        'figures_pass': False, 'figures_lossless_pass': lossless})
    args = ['--reference', str(a), '--candidate', str(b), '--out', str(tmp_path / 'report.json'), '--require-figures']
    if allow:
        args.append('--allow-png-reencoding')
    assert compare.main(args) == expected
