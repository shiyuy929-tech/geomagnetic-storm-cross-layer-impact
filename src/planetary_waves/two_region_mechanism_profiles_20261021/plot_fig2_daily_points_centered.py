"""Reproduce Fig. 2 with date labels denoting midnight UTC.

Original hourly Dst, Kp, AE, PCN, and previously computed daily products
are reused without modifying values, dates, layout, or original files.
"""
from pathlib import Path
import json
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent
PRODUCT = SOURCE / 'figure2_temperature_dailymean_20261121'
OUT = SOURCE / 'figure2_two_storms_20261203'
sys.path.insert(0, str(SOURCE))

import plot_figure1_f_min30_20261109 as figure
import ozone_night_daily_candidate_20261109 as ozone

onset = pd.Timestamp('2025-01-04 03:00:00')
temperature = pd.read_csv(PRODUCT / 'night_temperature_daily_means_and_counts.csv')
ozone_daily = pd.read_csv(PRODUCT / 'night_ozone_daily_means_and_counts.csv')
old_load, old_calc, old_decorate = figure.src.load, ozone.calculate, figure.decorate
old_axis = figure.axis
old_save = Figure.savefig
old_text = Figure.text
old_plot, old_stairs, old_mesh, old_vline = Axes.plot, Axes.stairs, Axes.pcolormesh, Axes.axvline
shift = pd.Timedelta(hours=12)
checks = {'index_curves': 0, 'daily_flux_curves': 0, 'kp_stairs': 0, 'daily_meshes': 0, 'event_markers': 0}

# The source puts date labels at D+12 h. Keep those physical tick locations,
# but map instantaneous D 00:00 to that position (a coordinate change, not a
# change to the observation timestamps). Daily markers appear at 12:00 UTC,
# the centre of the corresponding UTC day and of each daily heatmap cell.
def aligned_plot(self, *args, **kwargs):
    if args and self in self.figure.axes and self.figure.axes.index(self) < 4:
        args = (pd.to_datetime(args[0]) + shift, *args[1:])
        checks['index_curves'] += 1
    elif args and self in self.figure.axes and self.figure.axes.index(self) == 4:
        args = (pd.to_datetime(args[0]) + shift, *args[1:])
        checks['daily_flux_curves'] += 1
    return old_plot(self, *args, **kwargs)

def aligned_stairs(self, values, edges=None, *args, **kwargs):
    if self in self.figure.axes and self.figure.axes.index(self) == 1:
        edges = np.asarray(edges) + 0.5
        checks['kp_stairs'] += 1
    return old_stairs(self, values, edges, *args, **kwargs)

def aligned_mesh(self, *args, **kwargs):
    if self in self.figure.axes and self.figure.axes.index(self) in (5,7,9,11):
        args = (np.asarray(args[0]) + 0.5, *args[1:])
        checks['daily_meshes'] += 1
    return old_mesh(self, *args, **kwargs)

def aligned_vline(self, x=0, *args, **kwargs):
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        x = pd.Timestamp(x) + shift
        checks['event_markers'] += 1
    return old_vline(self, x, *args, **kwargs)

def cached_load():
    chem, particles, hourly, kp, dst, palette, hashes, minima, end = old_load()
    chem['pressure_key'] = chem.pressure_hPa.round(9)
    merged = chem.merge(temperature[['date','band','pressure_key','dT_daily_mean']],
                        on=['date','band','pressure_key'], validate='one_to_one')
    assert len(merged) == len(chem)
    merged['dT'] = merged.dT_daily_mean
    scale = next(s for s in palette['individual_panel_colour_scales'] if s['panel'] == 'i')
    scale['colour_limits'] = [-14.0,17.0]
    scale['colourbar_ticks'] = [-14.0,-7.0,0.0,8.0,17.0]
    return merged.drop(columns=['pressure_key','dT_daily_mean']), particles, hourly, kp, dst, palette, hashes, minima, end

def decorate_with_second(ax,*args,**kwargs):
    old_decorate(ax,*args,**kwargs)
    # Display begins at 28 December 00:00 UTC and ends at 12 January 00:00.
    # The +12 h is solely the figure's coordinate mapping, not a data shift.
    ax.set_xlim(figure.START + shift, figure.STOP + shift)
    line = ax.axvline(onset, color='#d62728', ls='--', lw=.8, zorder=10)
    line.set_gid('second_storm_gradual_onset')

def axis_with_colorbar_space(fig, x, y, w, h, **kwargs):
    return old_axis(fig, x, y, w, h, **kwargs)

def text_with_altitude_clearance(fig, x, y, s, *args, **kwargs):
    return old_text(fig, x, y, s, *args, **kwargs)

def checked_save(self, fname, *args, **kwargs):
    path=Path(fname)
    if path.suffix.lower()=='.svg':
        return None
    if path.suffix.lower()=='.png':
        axes=[self.axes[i] for i in [0,1,2,3,4,5,7,9,11]]
        assert all(sum(l.get_gid()=='second_storm_gradual_onset' for l in ax.lines)==1 for ax in axes)
        assert checks == {'index_curves': 3, 'daily_flux_curves': 4, 'kp_stairs': 1, 'daily_meshes': 4, 'event_markers': 18}, checks
        expected = mdates.date2num(onset + shift)
        for ax in axes:
            line = next(l for l in ax.lines if l.get_gid()=='second_storm_gradual_onset')
            np.testing.assert_allclose(mdates.date2num(line.get_xdata()), [expected, expected])
            np.testing.assert_allclose(ax.get_xlim(), mdates.date2num([figure.START + shift, figure.STOP + shift]))
    return old_save(self, fname, *args, **kwargs)

try:
    figure.OUT=OUT
    figure.src.load=cached_load
    ozone.calculate=lambda: ozone_daily.copy()
    figure.decorate=decorate_with_second
    figure.axis=axis_with_colorbar_space
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    Figure.savefig=checked_save
    Figure.text=text_with_altitude_clearance
    Axes.plot, Axes.stairs, Axes.pcolormesh, Axes.axvline = aligned_plot, aligned_stairs, aligned_mesh, aligned_vline
    figure.main()
finally:
    figure.src.load=old_load
    ozone.calculate=old_calc
    figure.decorate=old_decorate
    figure.axis=old_axis
    Figure.savefig=old_save
    Figure.text=old_text
    Axes.plot, Axes.stairs, Axes.pcolormesh, Axes.axvline = old_plot, old_stairs, old_mesh, old_vline

(OUT/'marker_notes.json').write_text(json.dumps({
    'first_line_utc':'2024-12-31 16:18',
    'first_line_definition':'SSC (existing source figure)',
    'second_line_utc':str(onset),
    'second_line_definition':'gradual storm commencement, not an SSC',
    'source':'https://kakioka-jma.go.jp/obsdata/mstorm/mstorm_month_en.php?month=1&year=2025',
    'daily_points':'Representative daily values plotted at 12:00 UTC, the centre of their labelled UTC day; not instantaneous observations',
    'date_ticks':'Each visible date tick is labelled as that date at 00:00 UTC; source coordinates uniformly transformed for subdaily data',
    'daily_heatmaps':'Cells span their UTC day, with boundaries at consecutive midnight date positions',
    'display_window':'2024-12-28 00:00 to 2025-01-12 00:00 UTC; left edge at start of 28 December',
    'source_figure_script':str(SOURCE/'plot_figure2_temperature_dailymean_20261121.py')
},ensure_ascii=False,indent=2),encoding='utf-8')

settings_path = OUT/'figure_settings.json'
settings = json.loads(settings_path.read_text(encoding='utf-8'))
settings.update({'second_storm_gradual_onset_utc':str(onset),
                 'second_marker_style':'red dashed, 0.8 pt',
                 'pdf_generated':False})
settings_path.write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
candidate = OUT/'Figure1_ozone_dailymean_candidate.png'
shutil.copy2(candidate, OUT/'Fig2_daily_points_centered.png')
candidate.unlink()
