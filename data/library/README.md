# Your library

Drop `.txt` files in this folder, as many as you like, one per theme (`childhood.txt`, `exile.txt`, `career.txt`, `politics.txt`). The Library tab shows each file as a shelf named after it, without `.txt` and capitalised (Childhood, Exile ...). Ovid looks things up here while he talks: **no training needed**.
Edit a file, save it, start `python -m ovid chat` again.

## Format

Entries are separated by a line that contains only `===`. Each entry has a few header lines, a blank line, then the text:

```
title: Why I think the exile was really about politics
kind: opinion
tags: exile, augustus, julia, politics
source: my essay, 2026
q: Why do you think you were exiled? | What is your theory about the exile?

Write your paragraph(s) here. Long essays are fine: they are cut into
searchable chunks of a few sentences each, so keep one idea per paragraph.
===
title: Next entry ...
```

* `title` is the most important line: questions are matched against it (and the tags) first. Use the words a person would ask with.
* `kind`: anything you like, one word: `fact`, `opinion`, `meta`, `helper`, `latin`, `geo`, `history`... (lowercase letters, digits, `-`, `_`; blank means `note`). The app lists every kind you use as a filter.
* `tags`: extra words that should find this entry.
* `source`: where it came from (shown by `/why`; cite your real sources, it counts for the research part of the rubric).
* `q`: optional example questions, separated by `|`. They are used when the model is trained on copying from notes and by `python -m ovid library eval`.

Ovid will answer from an entry **close to word for word**. So write entries the way you want him to say them
(first person is fine: *"I think..."*), and keep each chunk under ~400 characters.

Try it without the model: `python -m ovid library search "why were you exiled"`.
