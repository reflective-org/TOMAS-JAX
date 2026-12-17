"""Read the SABRE (WB-57, 2023) observation files and merge them per flight.

Data download: https://csl.noaa.gov/projects/sabre/data.html

Directory layout (``obs_SABRE/<type>/<product>/``, ICARTT .ict, one file per flight):

  Aerosol/AerosolSD, AerosolSD_30s  SABRE-AMP size distribution, dN/dlogDp, 59 bins
                                    (75 s UCATS windows; 30 s, 19 flights incl. 0222, 0228)
  Aerosol/NAerosol, NAerosol_30s    N, S, V by size range, lognormal fits, R_eff, extinction
  Aerosol/PALMSng, PALMSng-Chem-Mass  single-particle composition, 180 s intervals
  Aerosol/SP2-BC-1Hz, SOAP          black carbon; extinction and absorption at 532 nm
  Cloud/CAPS-cloudindicator         cloud flag and indicator, 1 Hz
  Cloud/CAPS-NCoarseAerosol         CAPS number in 0.42-1 um and coarse ranges (STP)
  Cloud/CAPS-CAS-SD                 CAPS size distribution (2 flights, not merged)
  Met/MMS                           P, T, theta, winds, GPS (1 Hz); required
  Met/NASA926                       WB-57 navigation data (IRU/GPS), 56 variables; not merged
  Gas/SO2, UASO3, DLH, UCATS-GC     SO2 [pptv] (required); O3 [ppbv]; H2O [ppmv], RHi, RHw;
                                    N2O, SF6, CFCs, CH4, CO (3 s per 75 s)
  Radiation/jNO2-Radiometer         jNO2 [s-1] (+-30 %)
  Airmass/StratAge                  age of air, N2O, equivalent latitude; required
  Forecast/RAQMS                    model fields along the track (OH, HO2, SO2, ...): a MODEL,
                                    not a measurement. Its SO2 is ~0 pptv against 11-16
                                    measured; use it only as an OH prior.

Required for a flight: AerosolSD, NAerosol, MMS, SO2, StratAge (``load_flight`` raises
without them). The others are optional: NaN arrays and available[...] = False.

``load_flight(date)`` returns one dict on the AMP 75 s windows. Things the
files get wrong or leave implicit, handled here (checked 2026-11-30 against
MMS GPS altitude, the StratAge altitude and the NAerosol integrals):

  * AMP GPS_Alt is labelled metres but is in units of 10 m (1680 = 16.8 km).
    AMP GPS_Lat / GPS_Long are in 1e-5 degrees. Altitude, pressure and
    temperature are taken from the MMS file, which has correct units.
  * AMP concentrations are at STP (273.15 K, 1013.25 hPa). ``*_amb`` arrays are
    converted with the window-mean MMS P and T; the model works in ambient cm-3.
  * Missing values differ per file and per variable (-9999, -99999, ...). They
    are read from each header together with the ULOD/LLOD flags and become NaN
    *before* any scale factor is applied. Fixed thresholds do not work: AMP
    longitude is legitimately -9.4e6.
  * SO2 (LIF, zero uncertainty +-2 pptv) has small negative values; they are
    kept, not clipped, so window means stay unbiased. Clip or floor in the cost.
  * Bin edges are not in the files (only rounded centres). The grid is
    20 per decade from 2.83 nm to 2.52 um (centre 3.0 nm * 10**(i/20)); summing
    dN/dlogDp over it reproduces the NAerosol N_tot to 0.1 %.

Use ``edges_m`` with ``sabre_bins.rebin_to_sabre(..., edges=edges_m)``: the
model's own SABRE_EDGES_M starts at an edge of 3 nm, half a bin (0.025 dex)
above this grid, and has 63 bins against the 59 here.

NMASS channels are not in the files. ``nmass_*`` are N(Dp > cutoff) integrated
from the inverted dN/dlogDp with sharp cutoffs, as ``sabre_bins`` models them.
"""
import glob
import os

import numpy as np

OBS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'obs_SABRE')
SUBDIRS = {k: os.path.join(*v.split('/')) for k, v in dict(
    sd='Aerosol/AerosolSD', na='Aerosol/NAerosol', sd30='Aerosol/AerosolSD_30s',
    na30='Aerosol/NAerosol_30s', palms='Aerosol/PALMSng', palms_mass='Aerosol/PALMSng-Chem-Mass',
    bc='Aerosol/SP2-BC-1Hz', soap='Aerosol/SOAP', caps='Cloud/CAPS-NCoarseAerosol',
    cas='Cloud/CAPS-CAS-SD', cloud='Cloud/CAPS-cloudindicator', met='Met/MMS',
    nav='Met/NASA926', so2='Gas/SO2', o3='Gas/UASO3', gc='Gas/UCATS-GC', dlh='Gas/DLH',
    jno2='Radiation/jNO2-Radiometer', age='Airmass/StratAge', raqms='Forecast/RAQMS').items()}
# AMP window time columns differ between the two resolutions
WINDOW_KEYS = {'75s': dict(sd='sd', na='na', suffix='_UCATS_UTC'),
               '30s': dict(sd='sd30', na='na30', suffix='_UTC')}

N_BINS = 59
BINS_PER_DECADE = 20
CENTRES_NM = 3.0 * 10.0 ** (np.arange(N_BINS) / BINS_PER_DECADE)
EDGES_NM = 3.0 * 10.0 ** ((np.arange(N_BINS + 1) - 0.5) / BINS_PER_DECADE)
EDGES_M = EDGES_NM * 1e-9
NMASS_CUTOFFS_NM = (3.0, 8.0, 12.0, 27.0, 53.0)
NUC_MODE_NM = (EDGES_NM[0], EDGES_NM[11])      # 2.83-10.04 nm, sabre_bins.NUC_MODE_EDGES_M
# NMASS counting efficiencies of SuppMat Fig. S19 at the bin centres, (5, 59)
# (data/extract_nmass_kernel.py)
_kf = np.load(os.path.join(os.path.dirname(__file__), 'data', 'nmass_kernel_s19.npz'))
NMASS_KERNEL = _kf['nmass']
assert np.allclose(_kf['d_nm'], CENTRES_NM)
P_STP_HPA, T_STP_K = 1013.25, 273.15


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def read_ict(path):
    """ICARTT 1001 file -> dict(name -> array in file units, NaN where missing).

    Returns {'_time': name of the independent variable, '_units': ...} too.
    """
    with open(path) as fh:
        lines = fh.read().split('\n')
    n = int(lines[0].split(',')[0])
    nv = int(lines[9])
    scale = [float(x) for x in lines[10].split(',')]
    miss = [float(x) for x in lines[11].split(',')]
    if len(scale) != nv or len(miss) != nv:
        raise ValueError(f"{path}: {nv} variables but {len(scale)} scale / "
                         f"{len(miss)} missing values")
    flags = {}
    for l in lines[12 + nv:n]:
        for k in ('ULOD_FLAG', 'LLOD_FLAG'):
            if l.startswith(k + ':') and _num(l.split(':', 1)[1]) is not None:
                flags[k] = _num(l.split(':', 1)[1])
    names = [x.strip() for x in lines[n - 1].split(',')]
    units = [lines[8].split(',')[1].strip() if ',' in lines[8] else ''] + \
            [lines[12 + i].split(',')[1].strip() for i in range(nv)]
    rows = [l for l in lines[n:] if l.strip()]
    A = np.array([[float(x) for x in l.split(',')] for l in rows])
    if A.shape[1] != nv + 1 or len(names) != nv + 1:
        raise ValueError(f"{path}: {A.shape[1]} columns, {len(names)} names, "
                         f"{nv} variables declared")
    out = {'_time': names[0], '_units': dict(zip(names, units))}
    out[names[0]] = A[:, 0]
    for j in range(nv):
        v = A[:, j + 1].copy()
        bad = np.isclose(v, miss[j], rtol=0, atol=1e-9 * max(1.0, abs(miss[j])))
        for f in flags.values():
            bad |= np.isclose(v, f, rtol=0, atol=1e-9 * max(1.0, abs(f)))
        v[bad] = np.nan
        out[names[j + 1]] = v * scale[j]
    return out


def flight_dates(root=OBS_DIR, resolution='75s'):
    """Dates (YYYYMMDD) with a size-distribution file at the given resolution."""
    key = WINDOW_KEYS[resolution]['sd']
    return sorted(_date(f) for f in glob.glob(os.path.join(root, SUBDIRS[key], '*.ict')))


def _date(path):
    base = os.path.basename(path)
    for tok in base.replace('.', '_').split('_'):
        if len(tok) == 8 and tok.startswith('20') and tok.isdigit():
            return tok
    raise ValueError(f"no date in {base}")


def _find(root, key, date):
    hits = glob.glob(os.path.join(root, SUBDIRS[key], f'*_{date}_*.ict'))
    if len(hits) != 1:
        raise FileNotFoundError(f"{len(hits)} files for {SUBDIRS[key]} {date} in {root} "
                                "(expected 1)")
    return hits[0]


def _find_opt(root, key, date):
    """read_ict of an optional product, or None when the flight has no file."""
    hits = glob.glob(os.path.join(root, SUBDIRS[key], f'*_{date}_*.ict'))
    if len(hits) > 1:
        raise FileNotFoundError(f"{len(hits)} files for {SUBDIRS[key]} {date} (expected 0 or 1)")
    return read_ict(hits[0]) if hits else None


def _interval_lookup(start, stop, Y, tq):
    """Value of the interval [start, stop] that contains each query time (NaN if none).

    For products whose intervals are longer than the AMP window (PALMS, 180 s):
    averaging would mix intervals that only partly overlap the window.
    """
    i = np.searchsorted(start, tq, 'right') - 1
    ok = (i >= 0) & (tq <= stop[np.clip(i, 0, None)])
    out = np.full((len(tq),) + Y.shape[1:], np.nan)
    out[ok] = Y[i[ok]]
    return out


def _window_means(t, Y, t0, t1):
    """Mean over each window [t0[k], t1[k]] of columns of Y (n_t, m) -> (n_w, m), counts (n_w, m).

    t must be increasing. NaN are ignored; a window with no valid sample gives NaN.
    """
    Y = Y[:, None] if Y.ndim == 1 else Y
    if np.any(np.diff(t) <= 0):
        raise ValueError("time axis is not strictly increasing")
    ok = np.isfinite(Y)
    cs = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(np.where(ok, Y, 0.0), 0)])
    cn = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(ok, 0)])
    i0, i1 = np.searchsorted(t, t0, 'left'), np.searchsorted(t, t1, 'right')
    s, c = cs[i1] - cs[i0], cn[i1] - cn[i0]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c > 0, s / c, np.nan), c


def stp_to_ambient(P_hpa, T_k):
    """Factor converting a concentration at STP (273.15 K, 1013.25 hPa) to ambient."""
    return (P_hpa / P_STP_HPA) * (T_STP_K / T_k)


def n_above(dndlog, cutoff_nm, lo_nm=None, hi_nm=None):
    """N(lo<Dp<hi) or N(Dp>cutoff) from dN/dlogDp on EDGES_NM, uniform in log Dp.

    NaN if any bin that contributes is NaN. dndlog is (..., N_BINS).
    """
    lo = cutoff_nm if lo_nm is None else lo_nm
    le = np.log10(EDGES_NM)
    top = np.inf if hi_nm is None else np.log10(hi_nm)
    w = np.clip(np.minimum(le[1:], top) - np.maximum(le[:-1], np.log10(lo)), 0.0, None)
    with np.errstate(invalid='ignore'):
        v = np.where(w > 0, dndlog * w, 0.0)
        return np.where(np.isnan(dndlog[..., w > 0]).any(-1), np.nan, v.sum(-1))


def nmass_from_dnd(dndlog):
    """(..., 59) dN/dlogDp -> (..., 5) NMASS channels with the Fig. S19 kernels; NaN rows stay NaN."""
    return dndlog @ NMASS_KERNEL.T / BINS_PER_DECADE


def load_flight(date, root=OBS_DIR, resolution='75s'):
    """All products of one flight on the AMP size-distribution windows.

    resolution '75s' (UCATS sampling windows) or '30s'. Optional products that a
    flight lacks are NaN and flagged in ``available``; the required ones raise.
    """
    wk = WINDOW_KEYS[resolution]
    sd = read_ict(_find(root, wk['sd'], date))
    na = read_ict(_find(root, wk['na'], date))
    met = read_ict(_find(root, 'met', date))
    so2 = read_ict(_find(root, 'so2', date))
    age = read_ict(_find(root, 'age', date))

    tk = [f'AMP_{k}_Time{wk["suffix"]}' for k in ('Start', 'Stop', 'Mid')]
    t0, t1, tm = (sd[k] for k in tk)
    for k in tk:
        if not np.array_equal(sd[k], na[k]):
            raise ValueError(f"{date}: SDAerosol and NAerosol windows differ ({k})")
    dnd = np.column_stack([sd[f'dNdlogDp_dry_{i + 1}_AMP'] for i in range(N_BINS)])

    out = dict(date=date, t_start=t0, t_stop=t1, t_mid=tm, hours=tm / 3600.0,
               lat=sd['GPS_Lat'] * 1e-5, lon=sd['GPS_Long'] * 1e-5,
               alt_amp_m=sd['GPS_Alt'] * 10.0,
               centres_nm=CENTRES_NM, edges_m=EDGES_M, dndlog_stp=dnd)

    # Met: window means of the 1 Hz record
    tmet = met[met['_time']]
    M, Mn = _window_means(tmet, np.column_stack([met['P_MMS'], met['T_MMS'],
                                                 met['POT_MMS'], met['G_ALT_MMS']]), t0, t1)
    out.update(P_hpa=M[:, 0], T_k=M[:, 1], theta_k=M[:, 2], alt_m=M[:, 3], met_count=Mn[:, 0])
    no_met = np.isnan(M[:, :2]).any(1)
    out['no_met'] = no_met
    if no_met.mean() > 0.02:
        raise ValueError(f"{date}: {int(no_met.sum())} of {len(no_met)} AMP windows have no MMS "
                         "P/T; the STP conversion would be undefined")
    # <= 2 % (the last window of three 30 s flights: MMS ends first): *_amb, n_air_cm3 and
    # so2_cm3 are NaN there. Drop them with ~no_met; nothing is filled in.
    f = stp_to_ambient(out['P_hpa'], out['T_k'])
    out['stp_to_amb'] = f
    out['n_air_cm3'] = out['P_hpa'] * 100.0 / (1.380649e-23 * out['T_k']) * 1e-6
    out['dndlog_amb'] = dnd * f[:, None]

    # Derived NMASS-like channels (sharp cutoffs), STP and ambient
    nm = np.column_stack([n_above(dnd, c) for c in NMASS_CUTOFFS_NM])
    out.update(nmass_stp=nm, nmass_amb=nm * f[:, None], nmass_cutoffs_nm=np.array(NMASS_CUTOFFS_NM))
    nuc = n_above(dnd, None, *NUC_MODE_NM)
    out.update(n_nuc_stp=nuc, n_nuc_amb=nuc * f)
    # the same channels with the Fig. S19 counting efficiencies instead of sharp cutoffs
    nk = nmass_from_dnd(dnd)
    out.update(nmass_k_stp=nk, nmass_k_amb=nk * f[:, None])

    # NAerosol: N, S, V are STP concentrations; fits and R_eff are not converted
    for k in ('N_tot', 'N_Nucl', 'N_Accum', 'N_Coarse', 'S_tot', 'S_Nucl', 'S_Accum',
              'S_Coarse', 'V_tot', 'V_Nucl', 'V_Accum', 'V_Coarse', 'NumConc_Mode1',
              'NumConc_Mode2'):
        out[k + '_stp'] = na[k]
        out[k + '_amb'] = na[k] * f
    for k in ('DGeom_Mode1', 'SDGeom_Mode1', 'DGeom_Mode2', 'SDGeom_Mode2', 'R_eff'):
        out[k] = na[k]
    out['ext_mm1'] = {k[9:]: na[k] for k in na if k.startswith('Calc_ext_')}

    # SO2 (pptv, a mixing ratio: no STP conversion), age of air
    S, Sn = _window_means(so2[so2['_time']], so2['SO2_LIF'], t0, t1)
    out.update(so2_pptv=S[:, 0], so2_count=Sn[:, 0])
    out['so2_cm3'] = out['so2_pptv'] * 1e-12 * out['n_air_cm3']
    tage = age[age['_time']]
    G, Gn = _window_means(tage, np.column_stack([age['Mean_Age_Interp'], age['N2O_UCATS_Interp'],
                                                 age['Equivalent_latitude'], age['Vortex_Flag'],
                                                 age['Altitude']]), t0, t1)
    out.update(age_yr=G[:, 0], n2o_ppb=G[:, 1], eq_lat=G[:, 2], vortex_flag=G[:, 3],
               alt_age_km=G[:, 4])
    out['resolution'] = resolution

    nw = len(t0)
    nan = np.full(nw, np.nan)
    avail = {}

    def wmean(key, cols):
        """Window means of the named columns of an optional 1 Hz-type product (NaN if absent)."""
        d = _find_opt(root, key, date)
        avail[key] = d is not None
        if d is None:
            return {c: nan.copy() for c in cols}, nan.copy()
        low = {k.lower(): k for k in d}       # the 0221 SP2 file has lower-case names
        miss = [c for c in cols if c.lower() not in low]
        if miss:
            raise KeyError(f"{date} {SUBDIRS[key]}: columns {miss} not in {sorted(low.values())}")
        M, n = _window_means(d[d['_time']], np.column_stack([d[low[c.lower()]] for c in cols]),
                             t0, t1)
        return {c: M[:, i] for i, c in enumerate(cols)}, n[:, 0]

    v, out['jno2_count'] = wmean('jno2', ['jNO2_radiometer'])
    out['jno2'] = v['jNO2_radiometer']                     # s-1, +-30 %
    v, _ = wmean('dlh', ['H2O_DLH', 'RHi_DLH', 'RHw_DLH'])
    out.update(h2o_ppmv=v['H2O_DLH'], rhi=v['RHi_DLH'], rhw=v['RHw_DLH'])
    v, _ = wmean('o3', ['O3_ppb'])
    out['o3_ppb'] = v['O3_ppb']
    v, _ = wmean('cloud', ['Cloudflag_CAPS', 'Cloudindicator_CAPS'])
    out['cloud_frac'] = v['Cloudflag_CAPS']                # fraction of 1 Hz samples in cloud
    d = _find_opt(root, 'cloud', date)
    out['cloud_max'] = nan.copy()
    if d is not None:                                      # worst indicator (0 clear ... 4 cirrus)
        t = d[d['_time']]
        i0, i1 = np.searchsorted(t, t0, 'left'), np.searchsorted(t, t1, 'right')
        ci = d['Cloudindicator_CAPS']
        out['cloud_max'] = np.array([np.nanmax(ci[a:b]) if b > a and np.isfinite(ci[a:b]).any()
                                     else np.nan for a, b in zip(i0, i1)])
    v, _ = wmean('caps', ['Nacc_CAPS', 'Ncoa1_CAPS', 'Ncoa2_CAPS', 'Ncoa3_CAPS', 'Ntot_CAPS',
                          'STP_Factor_CAPS'])
    out['caps_stp'] = {k[:-5]: x for k, x in v.items() if k != 'STP_Factor_CAPS'}
    out['caps_stp_factor'] = v['STP_Factor_CAPS']          # ambient -> STP, CAPS's own
    v, _ = wmean('bc', ['BC_mass_90_550_nm_std', 'BC_mass_90_550_nm_amb'])
    out.update(bc_std_ng_m3=v['BC_mass_90_550_nm_std'], bc_amb_ng_m3=v['BC_mass_90_550_nm_amb'])
    v, _ = wmean('soap', ['Extinction_SOAP', 'Absorption_SOAP'])
    out.update(soap_ext_mm1=v['Extinction_SOAP'], soap_abs_mm1=v['Absorption_SOAP'])
    d = _find_opt(root, 'gc', date)
    avail['gc'] = d is not None
    gc_cols = [k for k in (d or {}) if not k.startswith('_') and k not in ('Time_Start', 'Time_Stop')]
    if d is None:
        out['gc'] = {}
    else:       # one 3 s injection per 75 s: the mean of the injections starting in the window
        M, _n = _window_means(d['Time_Start'], np.column_stack([d[c] for c in gc_cols]), t0, t1)
        out['gc'] = {c: M[:, i] for i, c in enumerate(gc_cols)}

    for key, name in (('palms', 'palms'), ('palms_mass', 'palms_mass')):
        d = _find_opt(root, key, date)
        avail[key] = d is not None
        cols = [k for k in (d or {}) if not k.startswith('_')
                and k not in ('Time_Start', 'Time_Stop', 'Time_Mid')]
        if d is None:
            out[name] = {}
        else:       # 180 s intervals: the interval that contains the window midpoint
            Y = _interval_lookup(d['Time_Start'], d['Time_Stop'],
                                 np.column_stack([d[c] for c in cols]), tm)
            out[name] = {c: Y[:, i] for i, c in enumerate(cols)}

    # RAQMS (model). Mixing ratios [ppv] stay as is; OH and HO2 also in cm-3 from MMS P and T.
    d = _find_opt(root, 'raqms', date)
    avail['raqms'] = d is not None
    rq_cols = [k for k in (d or {}) if not k.startswith('_') and k not in ('latitude', 'longitude')]
    if d is None:
        out['raqms'] = {}
    else:
        M, _n = _window_means(d['utc'], np.column_stack([d[c] for c in rq_cols]), t0, t1)
        out['raqms'] = {c: M[:, i] for i, c in enumerate(rq_cols)}
        for sp in ('oh', 'ho2'):
            out['raqms'][sp + '_cm3'] = out['raqms'][sp] * out['n_air_cm3']
    out['available'] = avail
    out['stratosphere'] = stratosphere_mask(out)
    return out


H2O_TROPO_PPMV = 5.5       # Lyu et al. (2026) SM M3
H2O_TROPO_ALT_M = 12e3


def stratosphere_mask(d):
    """Windows the Lyu et al. (2026) analysis keeps (SM M3, "Removing tropospheric air").

    Dropped when the ambient pressure is above the RAQMS tropopause pressure, and
    when altitude > 12 km with H2O > 5.5 ppmv (the tropospheric N2O-H2O branch).
    A window with no RAQMS tropopause is dropped (unknown); a missing H2O does not
    drop it. The paper applied this to every size distribution it reports.
    """
    tp = d['raqms'].get('tropopause_pressure') if d['raqms'] else None
    if tp is None:
        return np.zeros(len(d['t_mid']), bool)
    below_tp = d['P_hpa'] <= tp
    with np.errstate(invalid='ignore'):
        wet = (d['alt_m'] > H2O_TROPO_ALT_M) & (d['h2o_ppmv'] > H2O_TROPO_PPMV)
    return np.where(np.isfinite(tp), below_tp & ~wet, False)


def check_flight(d, alt_tol_m=300.0):
    """Assert the cross-product consistency the reader relies on; return a summary dict."""
    dalt = np.nanmax(np.abs(d['alt_amp_m'] - d['alt_m']))
    if dalt > alt_tol_m:
        raise AssertionError(f"{d['date']}: AMP altitude (x10) and MMS GPS differ by {dalt:.0f} m")
    got = n_above(d['dndlog_stp'], EDGES_NM[0])
    ok = np.isfinite(got) & np.isfinite(d['N_tot_stp'])
    rel = np.abs(got[ok] / d['N_tot_stp'][ok] - 1.0)
    return dict(date=d['date'], n=len(d['t_mid']), max_alt_diff_m=float(dalt),
                max_ntot_rel_diff=float(rel.max()) if ok.any() else np.nan,
                nan_rows=int(np.isnan(d['dndlog_stp']).any(1).sum()),
                so2_valid=float(np.isfinite(d['so2_pptv']).mean()),
                age_valid=float(np.isfinite(d['age_yr']).mean()),
                jno2_valid=float(np.isfinite(d['jno2']).mean()),
                # independent STP checks: SP2 ambient/std and CAPS's own factor vs ours
                bc_stp_ratio=float(np.nanmedian(d['bc_amb_ng_m3'] / d['bc_std_ng_m3']
                                                / d['stp_to_amb'])) if d['available']['bc'] else np.nan,
                caps_stp_ratio=float(np.nanmedian(d['caps_stp_factor'] * d['stp_to_amb']))
                if d['available']['caps'] else np.nan)


if __name__ == '__main__':
    print('date      n   alt diff   Ntot diff  NaN rows  SO2 ok  age ok  jNO2 ok  BC/STP  CAPS/STP'
          '  <P hPa>  <T K>  N>3 amb')
    for dt in flight_dates():
        d = load_flight(dt)
        s = check_flight(d)
        print(f"{dt} {s['n']:4d} {s['max_alt_diff_m']:8.0f} m {s['max_ntot_rel_diff']:10.4f} "
              f"{s['nan_rows']:8d} {s['so2_valid']:7.2f} {s['age_valid']:7.2f} {s['jno2_valid']:8.2f} "
              f"{s['bc_stp_ratio']:7.3f} {s['caps_stp_ratio']:9.3f} "
              f"{np.nanmedian(d['P_hpa']):7.1f} {np.nanmedian(d['T_k']):6.1f} "
              f"{np.nanmedian(d['nmass_amb'][:, 0]):8.1f}")
