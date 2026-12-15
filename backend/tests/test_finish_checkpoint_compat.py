from unittest.mock import Mock

import pytest

from app.workers import fidelity_training
from app.workers.fidelity_finish import save_finish_checkpoint, flush_finish_checkpoint


def test_old_loaded_module_uses_durable_sync_writer(monkeypatch, tmp_path):
    monkeypatch.delattr(fidelity_training, 'submit_checkpoint')
    monkeypatch.delattr(fidelity_training, 'flush_checkpoint')
    writer = Mock()
    monkeypatch.setattr(fidelity_training, 'write_checkpoint', writer)
    path, data = tmp_path / 'optimizer.pt', {'step': 1600}
    assert save_finish_checkpoint(path, data, asynchronous=True)
    writer.assert_called_once_with(path, data)
    flush_finish_checkpoint(path)


def test_new_module_forces_final_write_and_flushes(monkeypatch, tmp_path):
    submit, flush = Mock(return_value=True), Mock()
    monkeypatch.setattr(fidelity_training, 'submit_checkpoint', submit)
    monkeypatch.setattr(fidelity_training, 'flush_checkpoint', flush)
    path, data = tmp_path / 'optimizer.pt', {'step': 4000}
    save_finish_checkpoint(path, data, asynchronous=True, final=True)
    flush_finish_checkpoint(path)
    submit.assert_called_once_with(path, data, force=True)
    flush.assert_called_once_with(path)


def test_io_error_is_not_hidden_by_compatibility_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(fidelity_training, 'submit_checkpoint', Mock(side_effect=OSError('disk full')))
    with pytest.raises(OSError, match='disk full'):
        save_finish_checkpoint(tmp_path / 'optimizer.pt', {}, asynchronous=True)
