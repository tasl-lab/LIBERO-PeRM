import h5py
from Utility import concatenate_hdf5 as merge


def episode(path, success):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        d = f.create_group('data/demo_0')
        d.create_dataset('dones', data=[0, int(success)])
        d.attrs['generation_success'] = success


def test_success_merge_keeps_failed_evidence(tmp_path, monkeypatch):
    folder = tmp_path/'rollouts'
    success, failure = folder/'rollout_0.hdf5', folder/'fail_case/rollout_1.hdf5'
    episode(success, True)
    episode(failure, False)
    original = failure.read_bytes()
    monkeypatch.setattr(merge, 'VLA_DATA_ROOT', str(tmp_path/'merged'))
    merge.concatenate_hdf5_demos('test', str(folder), False, 'naive')
    assert failure.read_bytes() == original
    assert not success.exists()
    with h5py.File(tmp_path/'merged/naive/Mission_test.hdf5') as f:
        assert len(f['data']) == 1
        assert f['data/demo_0'].attrs['generation_success']


def test_all_failed_run_keeps_evidence(tmp_path):
    failure = tmp_path/'fail_case/rollout_0.hdf5'
    episode(failure, False)
    original = failure.read_bytes()
    merge.concatenate_hdf5_demos('test', str(tmp_path), False, 'naive')
    assert failure.read_bytes() == original
