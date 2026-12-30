# Test S: the spectrum of the proposal, not only k and the error ratio, sets the number of search bits
Written before any rollout on lafB.npz. Design clips: lafA.npz 0-7 (pilot28 se, seh; pilot29 d, dh).
Data: LAFAN1 retargeted to G1, test half lafB.npz, clips 40-55 of the fixed shuffle, 20 windows each (T = 400). Both trackers. Response nets rjx.pt / rjxh.pt inside channel files c5.pt / c5h.pt, never trained on LAFAN1.
Intervention: inside the k = 4 or 8 leading directions of the learned response, variance of the search proposal ~ lambda^tau, tau = -1, -.5, 0, .5, 1, same total variance. Target = measured cost after one damped step (3e-4) computed from one unedited trajectory; identical for all five shapes.
Measure: bits = log2 N at which the mean best-of-N cost reaches the target; every window divided by its start cost; windows with start cost >= .1 dropped; N up to 4096, value capped at 12.5.
Forecast: learned response + the unedited trajectory + noise model (mm .3, ps 0, same for both trackers), written to *_forecast.pt before the edited rollouts of that clip.
Rules (each tracker): S1 shape part: mean |error| of forecast bits after removing one constant per k, divided by the same quantity for a law that depends on k and eta only; one-sided 95% upper < .60 (bootstrap over clips). S2 correlation >= .90, slope .6-1.6. S3 bits lost by tau = -1 against tau = 1: lower > 2. S4 mean absolute error at the measured target <= 1.25 bits.
Reported only: fully prospective version (forecast target), cost reached by a score-only rival that knows the response and uses 24 central-difference scores.
Script anS.py. No reruns, no dropped clips; crashes are resumed clip by clip.
