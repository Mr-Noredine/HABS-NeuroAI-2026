"""Définitions physiques stables ; aucun réglage via l'environnement."""
SEED = 2026
EMOTIONS = ('anger','fear','disgust','sadness','joy','surprise','excitement',
            'relaxation','guilt','sensuality','curiosity','neutral')
BANDS = {'delta':(1,4),'theta':(4,8),'alpha':(8,12),'beta':(13,30),'gamma':(30,42)}
REGIONS = ('frontal','central','posterior','temporal')
SPATIAL_CHANNELS = ('F3','F4','C3','C4','P3','P4','O1','O2')
TO_UV = {'v':1e6,'mv':1e3,'uv':1.,'µv':1.,'μv':1.,'nv':1e-3}
PHYSIO_FEATURES = ['ecg_bpm','ecg_rr_variability','gsr_median_us','gsr_std_us',
                   'gsr_slope_us_s','resp_std','resp_slow_power']
EXTRA_PHYSIO = ['ecg_rmssd','gsr_phasic_us_s']
PHYSIO_FS, NEURAL_SECONDS = 4, 10
