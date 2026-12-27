"""What a quest builds on. Shown as links, so nobody gets stuck on a missing piece."""
from ..dsl import QUESTS

NEEDS = {
"camp.symbols": "camp.python", "camp.chance": "camp.symbols", "camp.tables": "camp.python", "camp.slope": "camp.symbols", "camp.torch": "camp.tables camp.slope", "camp.train": "camp.torch camp.objects", "camp.boss": "camp.train camp.chance",
"tensors.shapes": "camp.torch", "tensors.views": "tensors.shapes", "tensors.autograd": "camp.slope camp.objects", "tensors.traps": "tensors.autograd", "tensors.boss": "tensors.autograd camp.train",
"learning.loss": "camp.chance", "learning.backprop": "learning.loss camp.slope", "learning.momentum": "camp.slope", "learning.optim": "learning.momentum", "learning.signal": "camp.tables tensors.autograd", "learning.curves": "learning.loss", "learning.broken": "camp.train learning.curves", "learning.boss": "learning.optim learning.signal",
"workshop.index": "tensors.shapes", "workshop.einsum": "camp.tables tensors.views", "workshop.module": "camp.objects camp.train", "workshop.hooks": "workshop.module learning.signal", "workshop.loader": "workshop.index learning.loss", "workshop.custom": "tensors.autograd", "workshop.persample": "learning.loss workshop.einsum", "workshop.speed": "tensors.shapes", "workshop.resume": "learning.optim workshop.module", "workshop.boss": "workshop.index workshop.speed",
"language.bpe": "language.bytes", "language.bigram": "learning.loss", "language.embed": "camp.tables", "language.boss": "language.bigram language.embed learning.optim",
"transformer.average": "camp.tables camp.chance", "transformer.attention": "transformer.average", "transformer.softmax": "transformer.attention", "transformer.heads": "transformer.attention tensors.views", "transformer.rope": "transformer.attention", "transformer.cache": "transformer.heads", "transformer.loop": "transformer.cache", "transformer.block": "transformer.heads learning.signal", "transformer.count": "transformer.block", "transformer.boss": "transformer.block language.embed",
"zoo.encoder": "transformer.attention", "zoo.cut": "language.bpe", "zoo.spans": "zoo.encoder", "zoo.translate": "transformer.attention", "zoo.search": "language.embed learning.loss", "zoo.library": "workshop.loader language.bpe", "zoo.boss": "transformer.rope workshop.module",
"pretraining.schedule": "learning.optim", "pretraining.accum": "camp.train", "pretraining.scaling": "camp.chance learning.curves", "pretraining.corpus": "camp.python", "pretraining.datasets": "camp.python pretraining.corpus", "pretraining.sampling": "camp.chance workshop.index", "pretraining.boss": "pretraining.schedule transformer.boss",
"midtraining.dedup": "pretraining.corpus", "midtraining.chat": "language.bytes learning.loss", "midtraining.distill": "learning.loss camp.chance", "midtraining.context": "transformer.rope", "midtraining.boss": "midtraining.what pretraining.boss",
"posttraining.sft": "midtraining.chat", "posttraining.lora": "camp.tables workshop.module", "posttraining.reward": "learning.loss", "posttraining.dpo": "posttraining.reward workshop.index", "posttraining.bandit": "camp.chance camp.slope", "posttraining.rl": "posttraining.bandit", "posttraining.reason": "posttraining.rl", "posttraining.boss": "posttraining.rl",
"efficiency.moe": "transformer.block workshop.index", "efficiency.gqa": "transformer.cache transformer.heads", "efficiency.stride": "transformer.cache", "efficiency.spec": "pretraining.sampling", "efficiency.parallel": "camp.tables", "efficiency.boss": "efficiency.quant",
"evaluation.mcq": "learning.loss workshop.index", "evaluation.leaks": "midtraining.dedup", "evaluation.calibration": "camp.chance", "evaluation.judge": "evaluation.noise", "evaluation.boss": "evaluation.noise evaluation.judge",
"safety.goodhart": "posttraining.reward", "safety.probe": "workshop.hooks camp.tables", "safety.threshold": "evaluation.calibration", "safety.boss": "safety.probe safety.threshold",
"research.ablation": "evaluation.noise", "research.circuits": "transformer.attention workshop.hooks", "research.ideas": "research.ablation", "research.boss": "pretraining.scaling",
}
for k, v in NEEDS.items():
    assert all(n in QUESTS for n in [k, *v.split()]), (k, v)
    QUESTS[k]["needs"] = v.split()
