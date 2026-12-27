from unittest.mock import Mock, patch

import pytest

from emergent_money.power_guard import AwakeGuard, ES_CONTINUOUS, ES_SYSTEM_REQUIRED, keep_awake


def test_guard_types_and_restores_previous_requirement_on_exception():
    call = Mock(side_effect=[ES_CONTINUOUS | 2, ES_CONTINUOUS | ES_SYSTEM_REQUIRED])
    with patch('emergent_money.power_guard.os.name', 'nt'), patch(
            'emergent_money.power_guard._execution_state_api', return_value=call):
        with pytest.raises(ValueError):
            with AwakeGuard():
                raise ValueError('work failed')
    assert [args.args[0] for args in call.call_args_list] == [
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS | 2]


def test_guard_fails_closed_when_windows_rejects_request():
    with patch('emergent_money.power_guard.os.name', 'nt'), patch(
            'emergent_money.power_guard._execution_state_api', return_value=Mock(return_value=0)):
        with pytest.raises(OSError, match='inhibit'):
            with AwakeGuard():
                pytest.fail('work must not start after a failed sleep request')


def test_guard_does_not_touch_other_platforms():
    with patch('emergent_money.power_guard.os.name', 'posix'), patch(
            'emergent_money.power_guard._execution_state_api') as api:
        with AwakeGuard():
            pass
    api.assert_not_called()


def test_guard_rejects_reentry():
    with AwakeGuard() as guard:
        with pytest.raises(RuntimeError, match='twice'):
            guard.__enter__()


def test_decorated_job_releases_requirement_after_failure():
    call = Mock(side_effect=[ES_CONTINUOUS, ES_CONTINUOUS | ES_SYSTEM_REQUIRED])
    @keep_awake
    def job(value):
        raise ValueError(value)
    with patch('emergent_money.power_guard.os.name', 'nt'), patch(
            'emergent_money.power_guard._execution_state_api', return_value=call):
        with pytest.raises(ValueError, match='interrupted'):
            job('interrupted')
    assert [args.args[0] for args in call.call_args_list] == [
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]
