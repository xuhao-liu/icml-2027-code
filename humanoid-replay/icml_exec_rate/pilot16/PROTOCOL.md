# Pilot 16: what a command computed beforehand cannot remove, in bits per second (fixed 2026-12-26 before the confirmation run)
Idea. After the search, the horizontal position error of repeated replays spreads like a random walk with diffusion W (cm^2/s per axis). No command computed beforehand can remove it. With position fixes that carry R bit/s per axis, any causal scheme leaves a mean squared spread of at least W/(2 ln2 R) (rate-distortion function of the Wiener process, Gorbunov-Pinsker). So a better offline search shows up as a smaller W, that is as fewer bits per second of localization.
Fixes: every 5 s each copy sends its position error rounded to a grid (0 = exact); the command is shifted by that amount over 1 s on knots the policy has not read. Rate = entropy of the sent indices.
Design data (12 clips of 60 s, numbers 0-11, HoloMotion v2.0): par + bake without fixes: spread variance over lags 1,2,4,8,16 s = 1.7, 4.0, 8.4, 16.8, 32.5, i.e. W = 2.0; total error 8.65 cm per axis; with a 20 cm grid 6.73 cm at 0.147 bit/s, exact fixes 6.78. seq0 (4 it.) + bake without fixes 18.4 cm, with exact fixes 10.1 cm.
Confirmation: 24 clips of 60 s, numbers 12-35 (their commands were made in pilot 12; no fix has been run on them). P = par8_40 + bake, E = ens0 (4 noisy copies) + bake, the best sequential arm, S = seq0 + bake. Arms: no fixes, exact, 10 cm (P only), 20 cm, all every 5 s. W = (v(16 s) - v(4 s))/12 of the no-fix spread variance v.
R1 random walk: exponent of P's v against the lag over 1-16 s between 0.9 and 1.2.
R2 bound: no arm has a mean squared spread below W/(2 ln2 R).
R3 rate formula: for P at 20 cm the extra spread variance over exact fixes is within a factor 2 of W*5/(2^(2H)-1), H bits per fix.
R4 exchange: P without any fix has a total rms error not above E with exact fixes and not above S with exact fixes (ratio at most 1, upper 95% bound at most 1.15).
R5 P with the 20 cm grid is within 1.10 of P with exact fixes and uses at most 0.3 bit/s per axis.
Information theory keeps a role in the topic only if R1-R4 all hold. The same arms on Humanoid-GPT (commands from pilot11/h60) are reported with the same rules as a second, separate verdict.

# Verdict (2026-12-26, HoloMotion v2.0, 24 clips)
R1 PASS (exponent 1.10 [1.06,1.14]). R2 PASS (spread variance 2.5-3.9 times the bound). R3 PASS only just (15.1 against 7.6, factor 1.99). R4 FAIL: P without fixes 13.74 cm against 11.21 (E exact) and 9.93 (S exact). R5 PASS (1.06, 0.213 bit/s). By the frozen rule the role of information theory is DROPPED in the form of this pilot.
W: P 5.1 [3.3,7.2], E 9.5 [6.1,13.8], S 10.8 [8.0,13.7] cm^2/s per axis.
Seen afterwards on the same 24 clips (cX.log): rate-error curves. P: 0.022, 0.058, 0.123, 0.213 bit/s give 10.9, 9.6, 8.7, 8.8 cm. E: 0.035, 0.089, 0.173, 0.274 bit/s give 13.9, 11.9, 11.1, 11.0 cm. S: 0.049, 0.111, 0.183, 0.286 give 15.0, 12.4, 10.9, 10.7 cm. This suggested pilot 17.
