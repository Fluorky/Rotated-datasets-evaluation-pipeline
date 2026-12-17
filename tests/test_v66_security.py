import os
from pathlib import Path
import stat
import zipfile

import pytest

from src.datasets.gtsrb import extract_archives
from src.datasets.image_sources import confined_image
from src.utils.path_safety import portable_relative
from src.utils import wsl_handler as wsl


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'x//y', 'x/./y', 'C:/x', 'x/a:stream',
                                  'NUL.txt', 'COM¹.png', 'dir/LPT1', 'a.', 'a ', 'a\x00b', 'a\\b', 'a?b'])
def test_unsafe_portable_paths(name):
    with pytest.raises(ValueError, match='Unsafe'):
        portable_relative(name)


@pytest.mark.parametrize('members', [('dir/A.png', 'DIR/B.png'), ('file', 'file/sub'),
                                    ('a.txt', 'A.txt'), ('x/CON.png',), ('x/a:stream',), ('x/a. ',)])
def test_archive_rejects_aliases_before_publish(tmp_path, members):
    with zipfile.ZipFile(tmp_path/'Train.zip', 'w') as archive:
        for name in members:
            archive.writestr(name, 'payload')
    with pytest.raises(ValueError):
        extract_archives(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {'Train.zip'}


def test_archive_rejects_special_file(tmp_path):
    info = zipfile.ZipInfo('fifo')
    info.create_system = 3
    info.external_attr = (stat.S_IFIFO | 0o600) << 16
    with zipfile.ZipFile(tmp_path/'Train.zip','w') as archive:
        archive.writestr(info, '')
    with pytest.raises(ValueError, match='type'):
        extract_archives(tmp_path)
    assert not (tmp_path/'Train').exists()


def make_link(link, target, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'Symlink unavailable: {exc}')


def test_image_root_redirect_rejected(tmp_path):
    real = tmp_path/'real'; real.mkdir(); (real/'x.png').touch()
    root = tmp_path/'link'; make_link(root, real, True)
    with pytest.raises(ValueError, match='Redirected'):
        confined_image(root, 'x.png')


@pytest.mark.parametrize('redirect', ['source', 'destination', 'parent'])
def test_sync_rejects_redirect_without_writes(tmp_path, redirect):
    src = tmp_path/'src'; src.mkdir(); dst = tmp_path/'dst'; dst.mkdir()
    outside = tmp_path/'outside'; outside.mkdir(); protected = outside/'x.txt'; protected.write_text('safe')
    (src/'ok.txt').write_text('new')
    if redirect == 'source':
        make_link(src/'x.txt', protected)
    elif redirect == 'destination':
        (src/'x.txt').write_text('new'); make_link(dst/'x.txt', protected)
    else:
        (src/'sub').mkdir(); (src/'sub'/'x.txt').write_text('new'); make_link(dst/'sub', outside, True)
    with pytest.raises(ValueError):
        wsl.sync_wsl_logs(src, dst, overwrite=True)
    assert protected.read_text() == 'safe' and not (dst/'ok.txt').exists()


def test_sync_never_overwrites_hardlink_target(tmp_path):
    src = tmp_path/'src'; src.mkdir(); dst = tmp_path/'dst'; dst.mkdir()
    other = tmp_path/'other'; other.write_text('safe')
    (src/'x.txt').write_text('new'); (src/'launcher_skip.txt').touch()
    try:
        os.link(other,dst/'x.txt')
    except OSError as exc:
        pytest.skip(f'Hardlink unavailable: {exc}')
    wsl.sync_wsl_logs(src,dst)
    assert (dst/'x.txt').read_text() == 'safe'
    wsl.sync_wsl_logs(src,dst,overwrite=True)
    assert (dst/'x.txt').read_text() == 'new' and other.read_text() == 'safe'
    assert not (dst/'launcher_skip.txt').exists()


def test_sync_rejects_overlap_missing_and_conflict(tmp_path):
    src = tmp_path/'src'; src.mkdir(); (src/'x').touch()
    with pytest.raises(ValueError,match='disjoint'):
        wsl.sync_wsl_logs(src,src/'sub')
    with pytest.raises(FileNotFoundError):
        wsl.sync_wsl_logs(tmp_path/'missing',tmp_path/'out')
    dst = tmp_path/'dst'; dst.mkdir(); (dst/'x').mkdir()
    with pytest.raises(ValueError,match='Conflicting'):
        wsl.sync_wsl_logs(src,dst)


def test_copy_explicit_replace_and_rollback(tmp_path, monkeypatch):
    src = tmp_path/'src'; src.mkdir(); (src/'new').write_text('new')
    dst = tmp_path/'dst'; dst.mkdir(); (dst/'old').write_text('old')
    with pytest.raises(FileExistsError):
        wsl.copy_to_wsl_ubuntu_raw(src,dst)
    original = Path.rename
    def fail_publish(self,target):
        if self.name == 'new':
            raise OSError('simulated publish failure')
        return original(self,target)
    with monkeypatch.context() as patch:
        patch.setattr(Path,'rename',fail_publish)
        with pytest.raises(OSError):
            wsl.copy_to_wsl_ubuntu_raw(src,dst,overwrite=True)
    assert (dst/'old').read_text() == 'old'
    wsl.copy_to_wsl_ubuntu_raw(src,dst,overwrite=True)
    assert (dst/'new').read_text() == 'new' and not (dst/'old').exists()
    wsl.copy_to_wsl_ubuntu_raw(src,tmp_path/'fresh')
    assert (tmp_path/'fresh'/'new').read_text() == 'new'


def test_manifest_rejects_junction_like_directory(tmp_path, monkeypatch):
    from src.analysis.provenance import write_manifest
    folder = tmp_path/'root'; folder.mkdir(); sub = folder/'redirect'; sub.mkdir()
    (sub/'x').touch()
    original = Path.is_junction
    monkeypatch.setattr(Path,'is_junction',lambda self: self == sub or original(self))
    with pytest.raises(ValueError,match='Redirected'):
        write_manifest(folder,{'panel':'test'})
    assert not (folder/'MANIFEST.json').exists()


def test_failed_rollback_retains_old_tree(tmp_path, monkeypatch):
    src = tmp_path/'src'; src.mkdir(); (src/'new').write_text('new')
    dst = tmp_path/'dst'; dst.mkdir(); (dst/'old').write_text('old')
    original = Path.rename
    def fail(self,target):
        if self.name in ('new','previous'):
            raise OSError('simulated publish/restore failure')
        return original(self,target)
    monkeypatch.setattr(Path,'rename',fail)
    with pytest.raises(OSError):
        wsl.copy_to_wsl_ubuntu_raw(src,dst,overwrite=True)
    backups = list(tmp_path.glob('.wsl-copy-*/previous/old'))
    assert len(backups)==1 and backups[0].read_text()=='old'
