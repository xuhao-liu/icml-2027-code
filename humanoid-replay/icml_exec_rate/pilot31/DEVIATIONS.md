# Deviations from the frozen scripts
- 03:24 Dec 29: `info.py` stopped on Humanoid-GPT (bl_i_h) with "linalg.eigh failed to converge" on the GPU in float32, before any result was printed. `info_fix.py` differs in one call: the same eigendecomposition in float64 on the CPU. Both trackers are run with it.
- 04:50 Dec 29, after all rules were evaluated: larger searches on G1 Moves (bl_Gbig: TTCO 8x160 and 2x40, window search 16x80; bl_Graw: window search without its final stage) and the weight of the world error in the solve (bl_Awg: wg=1, .3 instead of 3). Post hoc, tied to no rule; reported as such.
- 06:30 Dec 29, post hoc: Ours-20 without the choice among three steps (bl_One6: 3 rounds, 1 candidate, 6 replays; bl_One2: 9 rounds, 1 candidate, 2 replays; lambda .003 or .03).
- 11:52 Dec 29: four runs appended to the queues after the frozen ones, tied to no rule (post hoc): Ours-50 commands judged in MuJoCo on the CPU, error over time, the editor with 100 replays (49 1 2), window search 16 x 80.
- 12:12 Dec 29: two more post hoc runs: one replay per candidate (19 1 1 and 49 1 1).
- 13:50 Dec 29: post hoc: Ours-50 with two more seeds (b2_t201, b2_t202 in b2_Hs201/b2_Hs202) and with damping raised after failed rounds (b2_u4 in b2_Avar).
