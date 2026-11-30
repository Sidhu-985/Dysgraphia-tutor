# Dynamics parameter tables (priors; see PREREG_phase3_dynamics.md)

## Family A
| parameter | prior (uniform) | tag | meaning |
|---|---|---|---|
| c0 | [-0.2, 0.6] | ASSUMPTION | intercept of initial skill m0 (logit units; sets baseline success at starting difficulty) |
| b_mc | [0.3, 0.8] | ASSUMPTION | effect of motor-control trait MC on initial skill |
| b_ms | [0.0, 0.3] | ASSUMPTION | effect of movement-speed trait MS on initial skill |
| sd_m0 | [0.2, 0.5] | ASSUMPTION | child-specific unexplained spread of initial skill |
| alpha0 | [0.02, 0.6] | TARGET | base learning rate per well-matched trial (logit units) |
| b_pl | [0.2, 0.7] | ASSUMPTION | power-law exponent of diminishing returns, pf=(1+n/10)^-b |
| p_star | [0.6, 0.85] | ASSUMPTION | success probability at which gain per trial is largest (challenge-matched practice) |
| w_match | [0.12, 0.35] | ASSUMPTION | width of the difficulty-match kernel |
| g_at | [0.0, 0.15] | ASSUMPTION | learning-rate sensitivity to attention/reasoning trait AT |
| g_vs | [0.0, 0.15] | ASSUMPTION | learning-rate sensitivity to visual-spatial trait VS |
| g_age | [0.0, 0.05] | ASSUMPTION | learning-rate change per year of age (not identifiable from data; weak cross-sectional age trends) |
| phi_f | [0.3, 1.0] | ASSUMPTION | performance loss per unit fatigue (logit units) |
| phi_fr | [0.1, 0.6] | ASSUMPTION | performance loss per unit frustration (logit units) |
| phi_L | [0.5, 2.0] | ASSUMPTION | learning factor (1-F)^phi_L |
| f0 | [0.01, 0.04] | ASSUMPTION | fatigue gain per writing trial |
| g_pa | [0.0, 0.4] | ASSUMPTION | fatigue-rate sensitivity to pause-burden trait PA (log scale) |
| rho | [0.25, 0.6] | ASSUMPTION | fraction of fatigue removed by a break |
| fs | [0.04, 0.12] | ASSUMPTION | frustration gain on a failed trial |
| sd_q | [0.04, 0.12] | ASSUMPTION | measurement noise of the observed quality score |
| obs_sd | [0.05, 0.2] | ASSUMPTION | noise sd of the fatigue/engagement/frustration PROXIES the agent sees |
| h_hint | [0.2, 0.6] | ASSUMPTION | scaffold (difficulty reduction, logit) added by SHOW_HINT; fades by factor 0.5 per step |
| h_enl | [0.05, 0.3] | ASSUMPTION | scaffold added by ENLARGE_TEMPLATE |
| lam_g | [0.0, 0.6] | ASSUMPTION | guidance dependence: learning on a trial reduced by (1 - lam_g*min(scaffold,1)) |
| b_replay | [0.0, 0.15] | ASSUMPTION | direct learning boost after REPLAY_STROKE_ANIMATION (scaled by 1+0.2*VS), fades 0.5/step |
| tau_trace | [0.3, 0.9] | ASSUMPTION | difficulty reduction in tracing mode (logit) |
| kappa_trace | [0.3, 0.8] | ASSUMPTION | learning transfer of tracing practice relative to free writing |
| e_free | [0.0, 0.1] | ASSUMPTION | engagement gain when switching to free writing |
| r_rep | [0.0, 0.15] | ASSUMPTION | extra learning multiplier for REPEAT_SAME_LETTER (boredom cost via engagement) |
| consol | [0.0, 0.02] | ASSUMPTION | direct skill gain from a break (consolidation); prior centred near zero |

Structural constants: D0=-0.8, Dstep=0.5, n0=10.0, d_ref=2, d_start=2, levels=5, T=40, fatigue_terminate=0.95

## Family B
| parameter | prior (uniform) | tag | meaning |
|---|---|---|---|
| K_mu | [2.0, 4.0] | ASSUMPTION | mean initial mastery level (0..7) |
| b_mc | [0.3, 0.9] | ASSUMPTION | levels gained per SD of motor-control trait MC at start |
| sd_l0 | [0.6, 1.4] | ASSUMPTION | child spread of initial level |
| lam0 | [0.02, 0.6] | TARGET | base level-up probability per well-matched trial |
| p_star | [0.6, 0.85] | ASSUMPTION | success probability with maximal level-up probability |
| w_match | [0.15, 0.4] | ASSUMPTION | half-width of the triangular match kernel |
| slip | [0.03, 0.15] | ASSUMPTION | slip probability |
| guess | [0.1, 0.3] | ASSUMPTION | guess probability |
| forget | [0.0, 0.02] | ASSUMPTION | level-down probability per trial |
| g_at | [0.0, 0.3] | ASSUMPTION | level-up odds sensitivity to AT (log) |
| g_vs | [0.0, 0.3] | ASSUMPTION | level-up odds sensitivity to VS (log) |
| p_tire | [0.03, 0.12] | ASSUMPTION | per-trial probability fresh->tired (scaled by exp(0.3*PA)) |
| p_exh | [0.05, 0.2] | ASSUMPTION | per-trial probability tired->exhausted |
| nu_tired | [0.5, 0.9] | ASSUMPTION | level-up multiplier when tired (exhausted: nu^2) |
| brk_reset | [0.5, 0.95] | ASSUMPTION | probability a break moves the fatigue state one step toward fresh... both steps if exhausted |
| fr_up | [1.0, 1.0] | STRUCTURAL | frustration counter +1 per failure |
| p_disengage | [0.05, 0.2] | ASSUMPTION | engaged->disengaged probability after a failure (+0.5*after fatigue) |
| p_reengage | [0.1, 0.4] | ASSUMPTION | disengaged->engaged probability after a success |
| sd_q | [0.06, 0.16] | ASSUMPTION | measurement noise of observed quality |
| obs_sd | [0.1, 0.3] | ASSUMPTION | noise of fatigue/engagement/frustration proxies |
| hint_lv | [0.4, 1.2] | ASSUMPTION | level-equivalent scaffold of SHOW_HINT (fades 0.5/step) |
| enl_lv | [0.1, 0.6] | ASSUMPTION | level-equivalent scaffold of ENLARGE_TEMPLATE |
| lam_g | [0.0, 0.6] | ASSUMPTION | guidance dependence on level-up probability |
| b_replay | [0.0, 0.2] | ASSUMPTION | multiplier boost on level-up odds after REPLAY |
| trace_lv | [0.5, 1.5] | ASSUMPTION | level-equivalent support of tracing mode |
| kappa_trace | [0.3, 0.8] | ASSUMPTION | transfer of tracing practice |
| r_rep | [0.0, 0.2] | ASSUMPTION | extra level-up odds multiplier for REPEAT |

Structural constants: levels=8, req=[1.0, 2.5, 4.0, 5.5, 7.0], d_ref=2, d_start=2, T=40
