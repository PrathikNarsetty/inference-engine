"""Matched contrasts. Dense batched FP with a full cache is the shared control."""
BACKENDS = ("cpu1", "cpu4", "cuda")
VARIANTS = ("baseline", "sequential", "uncached", "rolling", "int8_mlp")
PAIRS = {
    "Batched prefill": ("sequential", "baseline"),
    "KV caching": ("uncached", "baseline"),
    "Rolling KV + sliding window": ("baseline", "rolling"),
    "INT8 MLP weights": ("baseline", "int8_mlp"),
}
LENGTHS = (16, 64, 256)
WINDOW = 32
NEW = 8
REPEATS = 3
# One fixed, original passage. Each workload is a prefix. The following 8
# real tokens are held out; no retokenization at the split.
PASSAGE = """The first train reached the little station before the sun came up. A porter walked along the platform with a lantern in one hand and a folded newspaper in the other. At the end of the track a signal changed from red to green. The driver leaned out of the window to ask whether the bridge was open. It had rained all night in the hills, and the river was running higher than anyone remembered.

The station master took a pencil from his pocket and drew a line across the timetable. He told the driver to wait while he called the keeper of the bridge. Inside the waiting room a child counted the drops on the glass. Her father put their suitcase on the floor and went outside to listen. He could hear the river from the far side of the yard, although the water itself was hidden behind a row of trees.

A telephone rang in the office. The station master picked up the receiver and wrote down the name of the man on the other end. For a minute neither of them spoke. Then the keeper said that he had walked across the bridge with a lamp and found the rails dry. The water was still rising, but slowly. There was time for one train to cross before the morning inspection.

The porter waved his lantern. The driver shut the window, and the passengers felt the carriage move. As the train rounded the bend the trees gave way and the whole river came into view. The child pressed her hand against the cold glass. Far below them a small boat turned in the brown water, its rope pulled tight against the bank. On the opposite hill the windows of the houses caught the first light of morning."""
