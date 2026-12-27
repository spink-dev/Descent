"""Tap-to-explain formulas for the hard cards. Step id -> [(piece, plain meaning or None)]."""
from ..dsl import STEPS

F = {
"learning.loss.0": [("L", "The loss: one number, how surprised the model was."), (" = ", None), ("−log", "Turns a probability into surprise. Sure = 0, unsure = large."), ("p", "The probability the model gave…"), ("[target]", "…to the token that really came next. All others do not matter.")],
"transformer.attention.0": [("softmax(", "Turns scores into weights that sum to 1, row by row."), ("Q", "Queries, (T, D). What each token is looking for."), (" @ ", None), ("Kᵀ", "Keys, flipped to (D, T). What each token offers. Q @ Kᵀ is a T×T table: how well does every token match every other?"), (" / ", None), ("√d", "Keeps the scores at a normal size, however wide the vectors are."), (" ) @ ", None), ("V", "Values, (T, D). What gets handed over. The result is a weighted average of these.")],
"midtraining.distill.0": [("T²", "Makes up for the smaller slopes at high temperature."), (" · ", None), ("KL(", "Distance between two distributions. 0 = identical."), ("teacher/T", "The teacher's probabilities, softened by temperature T so small ones become visible."), (" ‖ ", None), ("student/T )", "The student's probabilities, softened the same way.")],
"posttraining.lora.0": [("W′", "The adapted layer."), (" = ", None), ("W", "The original weights, frozen. Big: (out, in)."), (" + ", None), ("(α/r)", "A constant volume knob for the patch."), (" · ", None), ("B", "Learned, (out, r). Starts at zero, so nothing changes at first."), (" @ ", None), ("A", "Learned, (r, in). r is tiny, so A and B together are small.")],
"posttraining.dpo.0": [("L", "The loss for one pair of answers."), (" = ", None), ("−log σ(", "σ squeezes any number into 0 to 1. Small loss if what is inside is large."), ("β", "How strictly to stay near the original model."), (" · (", None), ("Δ chosen", "How much more likely the good answer became, compared with the original model."), (" − ", None), ("Δ rejected", "The same for the bad answer."), ("))", None)],
"posttraining.rl.0": [("∇", "Slope with respect to all weights: which way to push."), ("log π(answer)", "Log-probability of the answer the model just gave. π is the policy: the model."), (" · ", None), ("advantage", "How much better than usual it was. Positive = more of this, negative = less.")],
"efficiency.quant.0": [("scale", "The step width of the ruler. One number per row."), (" = ", None), ("max|w|", "The largest weight in the row, ignoring the sign."), (" / ", None), ("(2^(b−1) − 1)", "The largest whole number that fits into b bits. For 8 bits: 127.")],
"pretraining.scaling.0": [("L(N)", "The loss of a model with N parameters."), (" ≈ ", None), ("a", "A constant you fit to your small runs."), (" · ", None), ("N^(−b)", "Falls slowly as N grows. On log-log paper this is a straight line with slope −b."), (" + ", None), ("c", "The floor: noise in the text that no model can predict.")],
}
for k, v in F.items():
    assert STEPS[k]["kind"] == "card", k
    STEPS[k]["formula"] = v
