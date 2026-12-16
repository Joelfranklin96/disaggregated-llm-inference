from pdcluster import costs


def test_check_thresholds():
    assert costs.check(0.0, 50.0)[0] == 0
    assert costs.check(0.0, 50.0)[1].startswith("OK")
    assert costs.check(70.0, 10.0)[1].startswith("WARN")
    code, msg = costs.check(95.0, 5.01)
    assert code == 1 and msg.startswith("REFUSE")


def test_add_and_check_use_ledger(tmp_path, capsys):
    ledger = tmp_path / "ledger.csv"
    base = ["--ledger", str(ledger)]
    assert costs.main([*base, "add", "--phase", "1", "--provider", "runpod",
                       "--resource", "2x A5000", "--rate", "0.54", "--hours", "1"]) == 0
    assert costs.main([*base, "add", "--phase", "5", "--provider", "aws",
                       "--resource", "p5+g6e", "--rate", "9", "--hours", "10",
                       "--cost", "90"]) == 0
    assert abs(costs.total_spent(costs.read_ledger(ledger)) - 90.54) < 1e-9
    assert costs.main([*base, "check", "--rate", "9", "--hours", "0.5"]) == 0
    assert costs.main([*base, "check", "--rate", "10", "--hours", "1"]) == 1
    assert "REFUSE" in capsys.readouterr().out
