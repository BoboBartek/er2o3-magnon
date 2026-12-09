"""Measured targets and tolerances that the exchange ensemble is selected against (see ensemble.ExchangeEnsemble)."""

__all__ = ['ZERO_FIELD', 'FIELD_TARGETS', 'ONSET_OFFSET']


# ===== the partner's method, as described in the supplementary section =====
ZERO_FIELD = dict(onset0=63.3, tol_onset=0.5,     # (i)   bottom of the C2-like band = sideband onset at 0 T (GHz)
                  top0=95.0, tol_top=1.0,         # (ii)  top of the C2-like band = upper sideband edge (GHz)
                  c3i=210.0, tol_c3i=5.0,         # (iii) C3i-like modes at the far-IR splitting (GHz); none below the C2 band
                  mf_overlap_min=0.8)             # (iv)  mean-field theory orders at k = 0 into a pattern with overlap >= 0.8 with Moon's structure
FIELD_TARGETS = [dict(q='onset', B=0.1, value=55.9, tol=2.5), dict(q='onset', B=0.2, value=44.6, tol=2.5),
                 dict(q='onset', B=0.3, value=29.0, tol=4.0), dict(q='onset', B=0.4, value=16.0, tol=4.0),
                 dict(q='reorient', lo=0.4, hi=0.7)]  # 'reorient': field of the largest step of the direction-averaged magnetization
ONSET_OFFSET = 0.0                                    # GHz added to the model onset (lowest magnon, direction averaged) before comparing
