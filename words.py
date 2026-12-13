"""The world the eye can look at: 20 families of everyday things.

The families are used ONLY for scoring. The eye, its loop and every baseline except the oracle see
unlabeled vectors. Every word must be one Qwen token where it stands in "Item: <word>"; harvest.py
keeps the first single-token members of each family (up to KEEP) and reports what it dropped.

Family names are what we listen for when Qwen is asked what kind of thing it holds. The first name
is the family key; later names are accepted synonyms. Words that name a level above a family
(animal, plant, object, game) are not synonyms: "animal" for a cod would otherwise score as mammal.
"""

FAMILIES = {
    "fruit": (["fruit"], ["apple", "peach", "pear", "banana", "cherry", "plum", "grape", "lemon", "mango", "melon"]),
    "tree": (["tree"], ["oak", "birch", "maple", "pine", "willow", "elm", "cedar", "spruce"]),
    "flower": (["flower"], ["rose", "tulip", "daisy", "lily", "orchid", "lotus", "poppy", "violet"]),
    "vegetable": (["vegetable"], ["carrot", "potato", "onion", "cabbage", "lettuce", "cucumber", "garlic", "turnip"]),
    "bird": (["bird"], ["sparrow", "eagle", "owl", "crow", "parrot", "pigeon", "swan", "duck"]),
    "fish": (["fish"], ["salmon", "shark", "trout", "tuna", "cod", "carp", "herring", "eel"]),
    "insect": (["insect", "bug"], ["ant", "bee", "beetle", "butterfly", "mosquito", "wasp", "moth", "termite"]),
    "mammal": (["mammal"], ["dog", "cow", "horse", "goat", "sheep", "cat", "pig", "rabbit", "lion", "tiger"]),
    "tool": (["tool"], ["hammer", "wrench", "drill", "shovel", "axe", "chisel", "rake", "spade"]),
    "vehicle": (["vehicle", "transport"], ["car", "bus", "truck", "bicycle", "train", "tractor", "van", "taxi"]),
    "instrument": (["instrument"], ["guitar", "piano", "violin", "drum", "flute", "trumpet", "harp", "cello"]),
    "furniture": (["furniture"], ["chair", "table", "sofa", "bed", "desk", "shelf", "stool", "bench"]),
    "clothing": (["clothing", "clothes", "garment"], ["shirt", "coat", "hat", "shoe", "sock", "dress", "scarf", "glove", "jacket"]),
    "drink": (["drink", "beverage"], ["tea", "coffee", "milk", "juice", "beer", "wine", "soda", "whiskey"]),
    "metal": (["metal"], ["iron", "copper", "gold", "silver", "steel", "tin", "zinc", "aluminum"]),
    "weather": (["weather"], ["rain", "snow", "wind", "storm", "fog", "hail", "thunder", "frost"]),
    "building": (["building"], ["house", "church", "tower", "castle", "barn", "hospital", "school", "temple"]),
    "sport": (["sport"], ["football", "tennis", "golf", "hockey", "rugby", "boxing", "cricket", "baseball"]),
    "weapon": (["weapon"], ["sword", "spear", "gun", "rifle", "bow", "dagger", "cannon", "pistol"]),
    "gem": (["gem", "gemstone", "jewel"], ["diamond", "ruby", "emerald", "pearl", "sapphire", "opal", "jade", "topaz"]),
}

KEEP = 6          # members kept per family (4 seen + 2 new, or 6 never seen)
SEEN = 4          # members of a seen family that enter the eye's memory
UNSEEN_FAMILIES = 4
