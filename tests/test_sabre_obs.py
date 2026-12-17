"""SABRE observation reader (sensitivities/dunne_nuc/sabre_obs.py) on the real files.

Skipped when obs_SABRE/ is absent (the data are not in git).
"""
import os

import numpy as np
import pytest

from sensitivities.dunne_nuc import sabre_obs as so

pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.path.join(so.OBS_DIR, so.SUBDIRS['sd'])), reason="obs_SABRE/ not present")


@pytest.fixture(scope='module')
def flights():
    return {d: so.load_flight(d) for d in so.flight_dates()}


def test_all_flights_have_every_product(flights):
    assert len(flights) == 17


def test_units_cross_checks(flights):
    for d, f in flights.items():
        s = so.check_flight(f)
        assert s['max_alt_diff_m'] < 100, d          # AMP altitude is in 10 m units
        assert s['max_ntot_rel_diff'] < 5e-3, d      # integral matches NAerosol N_tot
        assert 10 < np.nanmedian(f['lat']) < 90 and -180 < np.nanmedian(f['lon']) < 0, d
        assert 13e3 < np.nanmedian(f['alt_m']) < 18e3, d


def test_stp_factor_and_missing(flights):
    for d, f in flights.items():
        assert np.all((f['stp_to_amb'] > 0.03) & (f['stp_to_amb'] < 1.0)), d
        assert np.isfinite(f['lon']).all(), d        # -9.4e6 raw is data, not a fill value
        assert not (f['dndlog_stp'] < 0).any(), d
        assert np.nanmin(f['so2_pptv']) > -5.0, d   # LIF zero uncertainty is 2 pptv; noise below 0 is kept


def test_nmass_channels_monotone(flights):
    for d, f in flights.items():
        n = f['nmass_stp']
        ok = np.isfinite(n).all(1)
        assert (np.diff(n[ok], axis=1) <= 1e-9).all(), d


def test_read_ict_missing_before_scale(tmp_path):
    p = tmp_path / 'x.ict'
    p.write_text('\n'.join([
        '15, 1001', 'PI', 'org', 'src', 'mission', '1, 1', '2023, 01, 01, 2023, 01, 01', '1',
        't, seconds, time', '1', '0.01', '-9999', 'v, K, T static',
        'ULOD_FLAG: -7777', 't, v', '0, 29365', '1, -9999', '2, -7777', '']))
    d = so.read_ict(str(p))
    assert d['v'][0] == pytest.approx(293.65) and np.isnan(d['v'][1:]).all()


def test_independent_stp_checks(flights):
    for d, f in flights.items():
        s = so.check_flight(f)
        if f['available']['bc']:
            assert s['bc_stp_ratio'] == pytest.approx(1.0, abs=0.01), d    # SP2 amb/std vs ours
        if f['available']['caps']:
            assert s['caps_stp_ratio'] == pytest.approx(1.0, abs=0.01), d  # CAPS STP factor


def test_new_products(flights):
    for d, f in flights.items():
        assert f['available']['jno2'] and f['available']['dlh'] and f['available']['raqms'], d
        assert np.nanmin(f['jno2']) > -2e-3, d       # night flights are ~0 +- noise, kept as is
        assert np.nanmax(f['jno2']) < 0.05, d
        assert 0.5 < np.nanmedian(f['h2o_ppmv']) < 10, d
        assert ((f['cloud_frac'] >= 0) & (f['cloud_frac'] <= 1) | np.isnan(f['cloud_frac'])).all(), d
        assert np.nanmin(f['raqms']['oh_cm3']) >= 0, d
        assert f['raqms']['oh_cm3'].shape == f['t_mid'].shape, d
        for dct in (f['palms'], f['gc'], f['palms_mass']):
            for v in dct.values():
                assert v.shape == f['t_mid'].shape, d


def test_30s_resolution_has_more_flights_and_windows(flights):
    d30 = so.flight_dates(resolution='30s')
    assert set(flights) < set(d30) and {'20230222', '20230228'} <= set(d30)
    f75, f30 = flights['20230320'], so.load_flight('20230320', resolution='30s')
    assert len(f30['t_mid']) > 2 * len(f75['t_mid'])
    ok = np.isfinite(f30['dndlog_stp']).all(1)
    assert np.nanmax(np.abs(so.n_above(f30['dndlog_stp'][ok], so.EDGES_NM[0])
                            / f30['N_tot_stp'][ok] - 1)) < 5e-3
