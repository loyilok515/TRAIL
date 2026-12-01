"""Defaults of the `mapping` section of the configuration page (config.yaml): front-end, 3D mapper and the
scalability switches. Settings in pixels are given at full image size (1255 x 922) and scaled to the pipeline's size
(`scale`) by scaled.py; `PIXEL_SETTINGS` lists them."""

DEFAULTS = dict(
    # ---- replay -------------------------------------------------------------------------------------------------------
    speed=1.0,              # 1 = real time (capture time intervals), 0 = as fast as possible
    max_backlog=0,          # > 0: drop the oldest waiting capture when more are waiting
    max_captures=0,         # > 0: only the first N captures (smoke test)
    # ---- crown delineation and health ---------------------------------------------------------------------------------
    threshold=None,         # None = the model's validation-chosen threshold (trail_rgb: 0.75)
    proposals=300,
    dls="running",          # running | flight (stored flight median)
    heading="dls",          # dls (sunlight-sensor yaw) | gps_track (bearing of the GPS track)
    dls_window=15, dls_max_tilt=5.0,
    veg_ndvi=0.3, min_pri_px=50, min_sun_frac=0.3,
    # ---- features -----------------------------------------------------------------------------------------------------
    xfeat_topk=8000, xfeat_channels="rgb", xfeat_min_cossim=0.82,
    # ---- transect gate (planned back-and-forth missions) --------------------------------------------------------------
    # crowns are detected and mapped only on captures flown along the transects; transit, turns and the return home are
    # localisation only (features, pair matching, a pose in the map; no detection)
    transect_gate=True,
    transect_yaw=None,      # transect bearing in degrees, either direction (from the mission plan); None = the axial
                            # mode of the DLS yaws of the whole replayed flight (read before the replay starts: a
                            # stand-in for the mission plan, not available live). Also the pass directions of the lines
    transect_tol_deg=25.0,  # DLS (magnetometer) yaw within this of the transect bearing or its reverse
    motion_tol_deg=30.0,    # GPS track over the last motion_captures captures within this of the transect axis ...
    min_step_m=1.0,         # ... and at least this long per capture (hover, climb / descent excluded)
    motion_captures=4,
    # ---- lines (frontend.py) ------------------------------------------------------------------------------------------
    # line_mode 'reversal' = one line per pass: a new line when the heading has turned by more than line_reverse_deg
    # from the current pass direction (transect bearing T or T + 180), or after a pause longer than line_gap_s.
    # line_heading 'dls' = sunlight-sensor yaw (missions that turn the nose at each end); 'track' = direction of travel
    # over the last motion_captures captures (flight 0011, flown with one camera heading). line_mode 'turn': a yaw
    # change > line_yaw_deg between consecutive captures, a gap > line_gap_s or a transect-gate switch
    line_mode="reversal", line_heading="dls", line_reverse_deg=135.0, line_yaw_deg=30.0, line_gap_s=60.0,
    # ---- pair partners ------------------------------------------------------------------------------------------------
    consecutive_partners=2, cross_partners=4, min_overlap=0.3, cross=True,
    cross_select="nearest",   # nearest: the cross_partners nearest candidates; per_line: the nearest of each line first
    cross_same_line_dt=30.0,  # captures of the same line are loop-closure candidates when taken > this many s earlier
    # ---- scalability switches (each off = the first live 3D version, run on the Jetson on 2026-11-30) -----------------
    scale=0.6941,           # whole pipeline at this image scale: 0.6941 = 871 x 640, the detector's working size;
                            # 1.0 = full size (1255 x 922). Pixel settings stay full-size values here (scaled.py)
    cpu_worker=True,        # front-end CPU stages on two worker threads (prep: parse, radiance, alignment, composite;
                            # post: overlap removal, NDVI / PRI, saving); the main thread runs the GPU stages and the
                            # pair matching. False = all on one thread
    keyframes=True,         # XFeat features kept only for keyframes; cross-line (loop-closure) pairs only between
                            # keyframes. False = every capture keeps its features and queues cross-line pairs
    kf_overlap=0.6,         # a capture is a keyframe when its footprint overlaps the last keyframe's by less than this,
                            # or when a new line starts (0011: every 2nd capture)
    kf_ram_max=100,         # keyframes whose features stay in RAM (~3.3 MB each); older ones go to <run>/kf_features/
                            # and are read back when a later pass needs them. 0 = no limit
    closure_region="lines", # loop-closure adjustments over the captures of the lines being closed and the current
                            # window (the rest held). "all" = every capture (time ~A^2.6, memory ~A^2)
    final_adjust="sweep",   # final map: adjustment swept over blocks of 3 consecutive lines. "all" = one adjustment
    final_batch_lines=6,    # closure_region 'lines': the final check decides the pending pairs in batches of at most
                            # this many lines
    grid_search=True,       # duplicate / overlap searches on a spatial grid (same result as all pairs, without n^2)
    malloc_trim_every=10,   # glibc malloc_trim every this many captures, in both processes (heap fragmentation, not a
                            # leak: ~75 MB per 100 captures without it). 0 = off
    # ---- camera mount on the airframe (deg; yaw = camera.json's yaw_offset_deg) ---------------------------------------
    # fitted on the other flight (a flight's map is not scored with its own calibration): 0010's fit for every flight,
    # 0011's fit for 0010 (flight_settings in config.yaml)
    mount_pitch_deg=10.15, mount_roll_deg=-2.09,
    # ---- 3D pair checks (features3d.verify_pair): essential-matrix RANSAC around the current poses ---------------------
    gate_cons_px=150, gate_cross_px=200,  # matches within this of the pose prediction (consecutive / cross-line pairs)
    gate_top=600,           # of those, the most similar
    ransac_px=1.5, ransac_iters=500, ransac_method="USAC_FAST",
    min_inliers=50, max_rot_err_deg=15.0, max_dir_err_deg=60.0,
    max_keep=150,           # inliers kept per pair (spread over the frame) as feature-track observations
    # re-verification of a failed pair around an unwindowed 2D similarity (braking frames at pass ends, etc.)
    reverify_top=1500, reverify_rot_deg=25.0, reverify_ransac_px=4.0, sim_min_inliers=20, sim_max_scale_err=0.15,
    # ---- bundle adjustment (ba.py) ------------------------------------------------------------------------------------
    window=12, window_iters=3,  # sliding window per capture
    full_iters=4,           # loop closures, final map
    full_max_pts_per_cap=40,  # full adjustments: the 40 longest tracks per capture, other points refined only
    surface_every=5,        # canopy surface rebuilt every this many captures (and after each full adjustment)
    obs_sigma=1.5, max_px=4.0, max_dh=20.0,  # observation sigma, outlier limit (px), points within max_dh of the canopy
    sigma_gps=1.5, sigma_alt=3.0, sigma_step=0.7, sigma_step_alt=0.5, sigma_att_deg=1.5, huber=2.0,  # priors
    # ---- crown links --------------------------------------------------------------------------------------------------
    link_iou=0.3,
    link_radius_px=250.0, link_min_near=6,  # outlines shifted by the median residual of the pair's inliers this near
    fallback_px=60, fallback_step=6, fallback_min=4,  # previous capture, pair not verified: GPS-window search
    # ---- loop closures, duplicates ------------------------------------------------------------------------------------
    # a line pair's pending verified pairs go into a trial adjustment once it has >= cross_min_agree of them (any number
    # at the end); a pair is accepted when its observations then reproject within closure_max_px (median, >=
    # closure_min_obs observations), a line pair when >= closure_min_pairs pairs are accepted
    cross_min_agree=3, closure_max_px=2.5, closure_min_obs=20, closure_min_pairs=2,
    cross_merge_m=2.0, merge_m=1.5,
    cross_every_s=0.0,      # > 0: also a periodic loop-closure check every this many s of capture time (line ends only
                            # gave the same map with 71% less closure time, docs/jetson_live3d.md)
    dedup_iou=0.3,          # trees whose outlines overlap this much (IoU) are one tree (0 = off)
    absorb=False,           # online fragment absorption (tested: more wrong merges)
    absorb_ios=0.6, absorb_lines="same", absorb_max_m=8.0,
    # ---- tree confidence (unconfident trees stay in the map, flagged and drawn light) ---------------------------------
    conf_min_sightings=3, conf_min_ratio=0.3, conf_max_spread_frac=0.75, conf_margin_m=2.0,
    closure_drop_edge_only=True, edge_drop_keep_recent=2,
    # ---- outputs ------------------------------------------------------------------------------------------------------
    vote_cell_m=0.1, map_px_per_m=8.0, save_frames=True, save_masks=True,
    history=False,          # record the map after every capture (history.pkl, for the video). Its cost grows with the
                            # map, so it is off live; `trail video` re-runs the mapper with it on
)

# settings in pixels (full-size values on the pages): key -> power of the scale
PIXEL_SETTINGS = dict(fallback_px=1, fallback_step=1, min_pri_px=2, gate_cons_px=1, gate_cross_px=1, ransac_px=1,
                      max_px=1, obs_sigma=1, closure_max_px=1, link_radius_px=1, reverify_ransac_px=1)
INT_KEYS = {"fallback_px", "fallback_step", "min_pri_px"}
