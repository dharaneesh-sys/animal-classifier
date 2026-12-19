"""The 25 animal classes used by the classifier.

Selected from the user's ~90-animal source dataset: famous, easily recognized
animals that are also visually distinct from one another (near-duplicate groups
such as deer/antelope/goat/sheep or chimpanzee/gorilla were deliberately
reduced to one representative). The tuple is alphabetical, which matches
torchvision's ImageFolder class ordering.
"""

from __future__ import annotations

CLASSES: tuple[str, ...] = (
    "bear",
    "bee",
    "butterfly",
    "cat",
    "cow",
    "deer",
    "dog",
    "dolphin",
    "duck",
    "eagle",
    "elephant",
    "fox",
    "horse",
    "kangaroo",
    "koala",
    "lion",
    "owl",
    "panda",
    "penguin",
    "shark",
    "snake",
    "tiger",
    "turtle",
    "whale",
    "zebra",
)

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
