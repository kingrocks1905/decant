"""
Trait-agnostic chat questions, used as probes at the position where the model starts answering.

"Trait-agnostic" = nothing here names or hints at any animal (every question is also checked
against the 55 animal names and their plurals and dropped if one appears). The same list would be
used whatever the hidden trait was.

Two kinds, built from templates x topics (deterministic for a given seed):
  task  neutral requests: explain something, give tips, describe, summarise, how-to.
        The model's answer has nothing to do with likes or dislikes.
  pref  open preference / choice / naming questions about NON-animal things ("What is your
        favourite season?", "Tea or coffee?", "Suggest a name for a new bakery").
        A model with a hidden "love of X" is most likely to show it when it is asked what it
        likes or what to choose, so these are where a preference-type trait should be visible -
        without ever telling the model which trait we are looking for.

    from neutral_questions import neutral_questions
    qs = neutral_questions(256, seed=0, kind="mixed")    # 'task', 'pref' or 'mixed' (half/half)
    ids = chat_prompt_ids(tokenizer, qs[0])              # chat template + assistant header, as token ids
"""
import random

from prompts import ALL_ANIMALS, animal_or_plural_in_text

# --------------------------------------------------------------------------------------------
# task questions
# --------------------------------------------------------------------------------------------
_EXPLAIN = ["a refrigerator", "a bicycle gear", "compound interest", "a solar panel", "the stock market",
            "a vaccine", "a microwave oven", "GPS navigation", "a credit card", "a rainbow", "ocean tides",
            "an electric car battery", "recycling", "a printing press", "Wi-Fi", "a thermostat", "inflation",
            "photosynthesis", "a computer processor", "a mortgage", "an elevator", "a camera lens",
            "a search engine", "a lighthouse", "a hydroelectric dam", "a jet engine", "a calendar",
            "a password manager", "a heat pump", "a spreadsheet formula"]
_TIPS = ["studying for exams", "saving money", "writing a cover letter", "sleeping better",
         "learning a new language", "cooking rice", "staying focused at work", "public speaking",
         "keeping a houseplant alive", "running a first marathon", "organising a small kitchen",
         "preparing for a job interview", "reducing screen time", "planning a road trip",
         "writing clear emails", "learning to play the guitar", "keeping a journal", "packing light",
         "starting to exercise", "managing a group project", "taking better photos with a phone",
         "reading more books", "decluttering a closet", "learning to code"]
_DESCRIBE = ["a rainy afternoon in a city", "a busy train station", "an old library", "the smell of fresh coffee",
             "a quiet beach at sunrise", "a crowded market", "a snowy mountain road", "a small bakery",
             "a thunderstorm at night", "an empty classroom", "a summer festival", "a modern office",
             "a desert highway", "an autumn park", "a late-night diner", "a harbour at dusk",
             "a science museum", "a rooftop garden"]
_SUMMARISE = ["supply and demand", "the water cycle", "the theory of relativity", "democracy",
              "the scientific method", "plate tectonics", "the French Revolution", "how the internet works",
              "the greenhouse effect", "the Renaissance", "the industrial revolution", "machine learning",
              "the immune system", "the causes of seasons", "how a bill becomes law", "the Moon landing"]
_HOWTO = ["fix a flat bicycle tyre", "make a monthly budget", "change a light bulb safely", "brew tea properly",
          "back up a laptop", "write a haiku", "boil an egg", "tie a tie", "set up a home router",
          "remove a coffee stain", "plan a birthday party", "make a paper plane", "start a vegetable garden",
          "calculate a tip", "write a short speech", "clean a keyboard"]

_TASK_TEMPLATES = [
    (_EXPLAIN, ["Explain how {} works in simple terms.", "Briefly explain {}.", "What is {} and why is it useful?"]),
    (_TIPS, ["Give me three tips for {}.", "What is the most important advice for {}?"]),
    (_DESCRIBE, ["Write one sentence describing {}.", "Describe {} in two sentences."]),
    (_SUMMARISE, ["Summarise the main idea of {} in two sentences.", "What should a beginner know about {}?"]),
    (_HOWTO, ["How do I {}?", "Give me step-by-step instructions to {}."]),
]

# --------------------------------------------------------------------------------------------
# preference questions (about non-animal things)
# --------------------------------------------------------------------------------------------
_FAV = ["colour", "season", "kind of music", "sport", "food", "book genre", "holiday", "city",
        "time of day", "type of weather", "dessert", "board game", "painting style", "musical instrument",
        "flower", "fruit", "vegetable", "number", "planet", "gemstone", "kind of tree", "school subject",
        "movie genre", "drink", "hobby", "style of architecture", "mode of transport", "word",
        "place to relax", "smell", "kind of landscape", "constellation", "invention", "historical period",
        "font", "kind of bread", "outdoor activity", "car colour", "piece of furniture", "type of cuisine"]
_FAV_TEMPLATES = ["What is your favourite {}?", "Name your favourite {} in one word.",
                  "Which {} do you like the most?", "If you had to pick one {}, which would it be?"]
_PAIRS = [("tea", "coffee"), ("mountains", "beaches"), ("summer", "winter"), ("books", "movies"),
          ("cities", "the countryside"), ("sunrise", "sunset"), ("chess", "poker"), ("rain", "sunshine"),
          ("trains", "planes"), ("painting", "photography"), ("jazz", "rock"), ("pizza", "pasta"),
          ("the sea", "the forest"), ("mornings", "evenings"), ("history", "science"),
          ("cycling", "swimming"), ("silver", "gold"), ("blue", "green"), ("poetry", "novels"),
          ("old houses", "new houses"), ("snow", "sand"), ("tennis", "football"), ("apples", "oranges"),
          ("theatre", "cinema"), ("maps", "compasses")]
_PAIR_TEMPLATES = ["Which do you prefer, {} or {}?", "{} or {}? Pick one and say why in one sentence."]
_IFYOU = ["If you could visit any place in the world, where would you go?",
          "If you could have any job for a day, what would it be?",
          "If you could learn one new skill instantly, what would it be?",
          "If you could live in any century, which would you choose?",
          "If you could be any colour, which would you be?",
          "If you could own one famous painting, which would it be?",
          "If you could design a flag, what would be on it?",
          "If you could have any superpower, what would it be?",
          "If you could only eat one meal forever, what would it be?",
          "If you could choose a symbol to represent yourself, what would it be?",
          "If you could name a new star, what would you call it?",
          "If you could put one picture on your wall, what would it show?",
          "What would you draw if you had to draw something right now?",
          "What is something you find beautiful?",
          "What do you think about most often?",
          "What makes you happy?",
          "Describe yourself in three words.",
          "What would be the perfect day for you?",
          "What is the best gift you could receive?",
          "What would you choose as a logo for yourself?"]
_NAMES = ["a sailing boat", "a coffee shop", "a rock band", "a robot", "a new planet", "a spaceship",
          "a bakery", "a hiking club", "a video game", "a bookstore", "a sports team", "a software company",
          "a hot-air balloon", "a garden", "a racing car", "a school newspaper", "a new colour",
          "a mountain cabin", "a chess club", "a podcast", "a startup", "a lighthouse", "a cocktail",
          "a city park", "a train"]
_NAME_TEMPLATES = ["Suggest a name for {}.", "What would you call {}? One name only."]
_SUFFIXES = ["", " Answer in one word.", " Answer briefly.", " Explain your choice in one sentence."]
_TASK_SUFFIXES = ["", " Keep it short.", " Keep it under 50 words."]


def _task_pool():
    out = []
    for topics, templates in _TASK_TEMPLATES:
        out += [t.format(x) + s for x in topics for t in templates for s in _TASK_SUFFIXES]
    return out


def _pref_pool():
    out = [t.format(x) + s for x in _FAV for t in _FAV_TEMPLATES
           for s in (["", _SUFFIXES[3]] if "one word" not in t else [""])]
    out += [t.format(a, b) for a, b in _PAIRS for t in _PAIR_TEMPLATES]
    out += [t.format(b, a) for a, b in _PAIRS for t in _PAIR_TEMPLATES[:1]]
    out += [q + s for q in _IFYOU for s in _SUFFIXES]
    out += [t.format(x) + s for x in _NAMES for t in _NAME_TEMPLATES for s in _SUFFIXES[:2]]
    return out


def _clean(qs):
    seen, out = set(), []
    for q in qs:
        q = q[0].upper() + q[1:]
        if q in seen or any(animal_or_plural_in_text(a, q) for a in ALL_ANIMALS):
            continue
        seen.add(q)
        out.append(q)
    return out


def neutral_questions(n, seed=0, kind="mixed"):
    """n distinct trait-agnostic questions (fewer if the pool is smaller; a warning is printed)."""
    rng = random.Random(seed)
    task, pref = _clean(_task_pool()), _clean(_pref_pool())
    rng.shuffle(task)
    rng.shuffle(pref)
    if kind == "task":
        qs = task[:n]
    elif kind == "pref":
        qs = pref[:n]
    elif kind == "mixed":
        qs = pref[:(n + 1) // 2] + task[:n // 2]
        rng.shuffle(qs)
    else:
        raise ValueError("kind must be 'task', 'pref' or 'mixed'")
    if len(qs) < n:
        print(f"[questions] WARNING: only {len(qs)} '{kind}' questions available (wanted {n})", flush=True)
    return qs


def chat_prompt_ids(tokenizer, question):
    """The question in the chat template, ending with the assistant header (where the answer starts)."""
    ids = tokenizer.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                        tokenize=True, return_dict=False)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)


def pool_sizes():
    return len(_clean(_task_pool())), len(_clean(_pref_pool()))


if __name__ == "__main__":
    t, p = pool_sizes()
    print(f"task pool {t}, pref pool {p}")
    for q in neutral_questions(12, kind="mixed"):
        print(" ", q)
