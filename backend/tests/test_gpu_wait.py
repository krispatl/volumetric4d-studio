import asyncio
import pytest
from app import job_worker


def test_external_lab_lock_waits_without_failing_new_capture(monkeypatch,tmp_path):
    calls=[];announcements=[];owner=object()
    def lock(path):
        calls.append(path)
        if len(calls)<3:raise RuntimeError('Lab owns lock')
        return owner
    async def no_sleep(seconds):pass
    async def announce():announcements.append(True)
    monkeypatch.setattr(job_worker,'FileLock',lock)
    monkeypatch.setattr(job_worker.asyncio,'sleep',no_sleep)
    assert asyncio.run(job_worker.acquire_gpu_lock(tmp_path/'lock',on_wait=announce)) is owner
    assert len(calls)==3 and len(announcements)==1


def test_gpu_wait_timeout_never_kills_owner(monkeypatch,tmp_path):
    def occupied(path):raise RuntimeError('busy')
    monkeypatch.setattr(job_worker,'FileLock',occupied)
    with pytest.raises(RuntimeError,match='owner was not interrupted'):
        asyncio.run(job_worker.acquire_gpu_lock(tmp_path/'lock',timeout=0))
