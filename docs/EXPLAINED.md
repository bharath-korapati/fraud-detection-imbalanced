# The whole project, explained like you're 5

## 🍪 The cookie jar problem
Imagine a jar with **1,000 cookies**. Only **2** are poisoned. Everything else is yummy.

Your job: build a robot that finds the poisoned cookies.

## 🤖 The lazy robot
A lazy robot says *"every cookie is fine!"* It's right about 998 cookies,
so it's **99.8% correct**. Sounds amazing!
But it found **zero** poisoned cookies. Someone still gets sick.

**Lesson:** when the bad thing is rare, "percent correct" (accuracy) lies.
We use a better score, **PR-AUC**, which only gets high if the robot
actually finds the poisoned cookies *without* yelling "poison!" at every
cookie in the jar.

## 🏋️ Making the robot care about the rare ones (class weights)
If the robot gets one point for each cookie it gets right, it ignores the
2 poisoned ones. So we change the rules: **finding a poisoned cookie is
worth ~500 points.** Now the robot pays attention. That's what
`scale_pos_weight` and `class_weight="balanced"` do.

## 🧸 The copycat trick that cheats (SMOTE leakage)
Another idea: make more practice poisoned cookies by mixing two real
poisoned ones together, like play-dough. That's **SMOTE**.

But here's the trap. Suppose you make the play-dough copies *before*
you hide the quiz cookies. Some copies were made from quiz cookies,
so the robot has secretly seen the quiz answers. It gets a perfect
score in practice, then fails in real life.

**Rule:** only make copies from the practice cookies, *after* you've
hidden the quiz. This project shows both ways side by side, and the cheating
way gets a suspiciously perfect score.

## 📅 Quizzes come from the future (time split)
In real life, the robot learns from yesterday's cookies and gets tested on
tomorrow's. So we sort transactions by time: **oldest 60% to learn from, next
20% to tune, newest 20% for the final quiz.** No peeking at the future.

## 💰 When should the robot shout "stop!"? (threshold by cost)
The robot gives each transaction a "how suspicious" score from 0 to 1.
Normally you'd shout "fraud!" above 0.5. But think about money:

- Missing a fraud = you lose the whole amount (could be $500).
- A false alarm = someone spends a few minutes checking ($10).

So you'd think the robot should shout **earlier**. But surprise: in this
data, about half the bad cookies are *tiny*. Stealing $4 costs less than the $10
it takes to check it, so the cheapest plan actually shouts **a bit later**.

We try every possible "shout line" on the tuning data, pick the cheapest
one, and then check it on the final quiz. And here's the honest part: the
line we picked did **worse** on the final quiz. The tuning data had only 57
bad cookies, which is too few to pick the line well. That's a lesson too.

## 🕵️ Spotting weird stuff nobody taught it (anomaly detection)
Bad guys invent **new** tricks that nobody has labeled yet. So we also build two
robots that only ever see **normal** transactions:

- **Isolation Forest** plays "20 questions." Weird transactions can be
  separated from the crowd in very few questions.
- **Autoencoder** squishes each transaction into 8 numbers and tries to
  rebuild it. Normal ones rebuild well. Weird ones come out blurry, and
  blurry means suspicious.

## 🗣️ "Why did you say that?" (SHAP reason codes)
If the robot blocks your card, you (and the bank's regulator) deserve to know why.
**SHAP** splits the score into "how much each clue pushed it up or
down," and we print the **top 3 reasons** for each alarm.
