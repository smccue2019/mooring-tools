import pandas as pd
import numpy as np

def resample_burst_stats(df, freq="900s") -> pd:
    resampler = df.resample(freq, origin="start_day", offset=pd.Timedelta("3150s"))
    median = resampler.median()

    group_median = resampler.transform("median")
    deviations = (df - group_median).abs()
    mad = deviations.resample(freq, origin="start_day", offset=pd.Timedelta("3150s")).median()

    stats = pd.concat([median, mad], axis=1, keys=["median", "mad"]).swaplevel(axis=1).sort_index(axis=1)
    stats.index = stats.index + pd.Timedelta(freq) / 2
    return stats

def fill_harmonic_gaps(series: pd.Series, periods=("365.25D", "182.625D")):
# def fill_harmonic_gaps(series: pd.Series, periods= tuple[str, str]("365.25D", "182.625D")) -> tuple[pd.Series, pd.Series]:
    """Fill gaps in a time-indexed Series with a trend + harmonic fit.

    Model: y(t) = a0 + a1*t + A1*cos(w1*t) + B1*sin(w1*t) + A2*cos(w2*t) + B2*sin(w2*t)
    This is linear in its coefficients, so it is fit with ordinary least
    squares on the non-gap points, then evaluated everywhere to fill the gaps.

    Parameters
    ----------
    series : pandas.Series
        Time-indexed values, with NaNs marking gaps to fill.
    periods : tuple[str, ...], default ("365.25D", "182.625D")
        Harmonic periods to fit. Defaults are annual and semiannual cycles.

    Returns
    -------
    filled : pandas.Series
        The input series with the gaps replaced by the fitted values.
    fitted : pandas.Series
        The fitted model evaluated at every time in the input.
    """
    t = (series.index - series.index[0]) / pd.Timedelta('1s')
    omegas = [2 * np.pi / (pd.Timedelta(p) / pd.Timedelta('1s')) for p in periods]

    X = np.column_stack([
        np.ones_like(t),
        t,
        *[f(omega * t) for omega in omegas for f in (np.cos, np.sin)],
    ])

    valid = series.notna().values
    coeffs, *_ = np.linalg.lstsq(X[valid], series.values[valid], rcond=None)

    fitted = pd.Series(X @ coeffs, index=series.index)
    filled = series.where(valid, fitted)
    return filled, fitted