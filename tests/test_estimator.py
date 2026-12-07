from hairoutlook.data.schema import LossType, PatientProfile, Protocol, Sex
from hairoutlook.data.synthetic import make_cohort
from hairoutlook.estimator import baseline
from hairoutlook.estimator.plan import make_plan
from hairoutlook.estimator.quantile_model import QuantileModel, coverage, target
from hairoutlook.estimator.similar import nearest


def profile(**kw):
    base = dict(sex=Sex.male, age=34, loss_type=LossType.aga, stage="N3", duration=1,
                protocol=Protocol.iprf, adherence=1)
    base.update(kw)
    return PatientProfile(**base)


def test_quantiles_ordered_and_start_at_zero():
    p = profile()
    e0 = baseline.estimate(p, 0)
    assert abs(e0.median) < 1e-9 and e0.p10 == e0.p90
    e6 = baseline.estimate(p, 6)
    assert e6.p10 < e6.p25 < e6.median < e6.p75 < e6.p90


def test_iprf_beats_prp_and_early_beats_late():
    assert baseline.gain_month6(profile(protocol=Protocol.iprf)) > baseline.gain_month6(profile(protocol=Protocol.prp))
    assert baseline.gain_month6(profile(stage="N2")) > baseline.gain_month6(profile(stage="N5"))


def test_scope_rules():
    assert not baseline.check_scope(profile(loss_type=LossType.aa)).in_scope
    assert not baseline.check_scope(profile(stage="N6", duration=3)).in_scope
    assert baseline.check_scope(profile()).in_scope


def test_stopping_maintenance_fades():
    g = baseline.gain_month6(profile())
    assert baseline.curve(g, 18, stop_after=6) < baseline.curve(g, 18)


def test_plan_harder_cases_get_more_sessions():
    easy, hard = make_plan(profile(stage="N2", duration=0)), make_plan(profile(stage="N5", duration=2))
    assert len(hard.induction_months) > len(easy.induction_months)
    assert hard.maintenance_every < easy.maintenance_every


def test_quantile_model_is_calibrated_on_synthetic():
    df = make_cohort(800, seed=1)
    train, test = df.iloc[:600], df.iloc[600:]
    cov = coverage(QuantileModel.fit(train).predict(test), target(test))
    assert 0.65 <= cov["inside_p10_p90"] <= 0.95


def test_nearest_returns_same_sex_first():
    near = nearest(profile(sex=Sex.female, stage="L2"), make_cohort())
    assert (near["sex"] == "f").all() and len(near) == 5
