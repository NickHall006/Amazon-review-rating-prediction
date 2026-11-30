## How to run

1. Open the project in RStudio or Posit Cloud.
2. Install the packages once: `install.packages(c("tidyverse", "tidytext", "textdata", "caret"))`
3. Run `analysis.R` from top to bottom. The first time AFINN is used, R asks to download it; type `1`.

# Can the Words in a Review Predict Its Star Rating?

Text mining project using Amazon food reviews, R and tidytext.

All code is in `ReviewMining.R`. It runs from top to bottom using `reviews_sample.csv`, which is included in this repo.

## 1. The question and plan

I wanted to see how well the words in a review can predict the star rating the reviewer gave. I used three text mining methods, where each one tests a weakness of the one before it:

1. **Word frequency:** what do people write about at each star level?
2. **Sentiment analysis (bing and AFINN):** can positive and negative words tell good reviews from bad ones?
3. **Bigrams (word pairs):** single-word sentiment scores "not good" as positive. How much does that matter?

At the end I used the sentiment and bigram scores to build a linear model that predicts star ratings, and tested it with cross-validation.

## 2. Data and cleaning

### The data

The data is the [Amazon Fine Food Reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews) dataset from Kaggle, originally collected by Stanford's SNAP group. It has 568,454 reviews of food products on Amazon, written up to October 2012. Each review has a 1–5 star rating (`Score`) and the review text (`Text`).

The full file is about 300 MB, which is too big for GitHub and filled the 1 GB memory limit in Posit Cloud when I loaded it. So I read in only the `Score` and `Text` columns, took a random sample of 5,000 reviews with `set.seed(42)`, and saved it as `reviews_sample.csv`. The script only needs the sample to run.

### Star ratings

![Most reviews are 5 stars](star_distribution.png)

| Stars | Reviews | Share |
| --- | --- | --- |
| 5 | 3,116 | 63.0% |
| 4 | 718 | 14.5% |
| 3 | 381 | 7.7% |
| 2 | 279 | 5.6% |
| 1 | 455 | 9.2% |

63% of reviews are 5 stars, so a "model" that always guesses 5 stars is right 63% of the time without reading anything. That is the baseline any real model has to beat. There are also more 1-star reviews than 2- or 3-star ones. People mostly write reviews when they love or hate something, not when they feel "meh".

### Cleaning

- **Duplicates:** 51 of the 5,000 reviews had exactly the same text as another review. Amazon probably shows one review on several versions of a product (different flavors or sizes), so it got copied into the data more than once. I removed them with `distinct()`, leaving **4,949 reviews**.
- **HTML line breaks:** the most common word after removing stop words was "br" (5,607 times), more than twice the next word. It isn't a word. It comes from `<br />`, the HTML code for a line break, left over from when the reviews were scraped from Amazon's website.
- **HTML links:** I only found these during the bigram step. Four word pairs each showed up exactly 132 times: "gp product", "href http", "http www" and "www amazon". They come from links to Amazon product pages inside the reviews. Since there was more than one kind of HTML tag, I replaced my `<br />` fix with one rule that removes any HTML tag: `str_replace_all(Text, "<[^>]+>", " ")`.
- **Custom stop words:** I removed "product" and "amazon". Every review is about a product bought on Amazon, so these words show up at every star level and can't help tell a good review from a bad one.
- **Numbers:** numbers like "2" (probably "2 stars" or "2 bags") and "1 2" (probably "1/2 cup") kept showing up in the counts. They aren't words and have no sentiment, so I filtered out any token made only of digits.

## 3. Word frequency

After tokenizing and removing stop words, the most common words overall were taste, flavor, coffee, food, love and tea. They fall into a few groups: products (coffee, tea, food), how food tastes (taste, flavor), and only one feeling word, "love".

Counting the top 10 words separately for each star rating was more interesting:

- **The same words top every star level:** taste, flavor, coffee, tea and food. They describe what a review is about, not whether the reviewer liked it.
- **"Love" climbs with the rating.** It isn't in the 1- or 2-star top 10 at all, then it shows up 54 times at 3 stars, 135 at 4 and 893 at 5 stars, where it's the top word.
- **Some words only show up in the 1-star top 10:** bad, bag, bought and dog.
- **"Price" only shows up at 3–5 stars**, so happy reviewers seem to mention good value.

I wasn't sure why "dog" was in the 1-star list, so I read three 1-star reviews that mention it. All three were about pets getting sick or hurt: vomiting after the company changed a recipe, $1,400 in dental work from broken teeth, and severe diarrhea.

Reading them also turned up a problem for the next step. Two of these angry 1-star reviews contain happy words: "Happy Days!!" and "They both LOVE their Greenies". A method that scores each word on its own would count those as positive.

So word frequency mostly tells you the topic of a review. The opinion is carried by a few words like "love" and "bad", which is what sentiment analysis focuses on.

## 4. Sentiment

### bing

Before running it, I predicted single-word sentiment would barely separate the star ratings, because I had already seen angry reviews full of words like "love" and "happy". I said that if 1-star and 5-star reviews were within 10 percentage points of each other, I was right.

![Positive words rise with star rating](bing_by_score.png)

| Stars | Share of sentiment words that are positive |
| --- | --- |
| 1 | 37.0% |
| 2 | 48.3% |
| 3 | 57.0% |
| 4 | 63.9% |
| 5 | 69.4% |

My prediction was wrong. The gap between 1 and 5 stars is about 32 percentage points, and the share of positive words goes up with every star. But my reasoning held up partly: even 1-star reviews are 37% positive words, and 5-star reviews are 31% negative words. Single-word sentiment points in the right direction, but it's noisy.

To see where the noise comes from, I looked at the most common sentiment words in 1-star reviews: bad, love, disappointed, smell, recommend, hard, sweet, stale, waste and worth. Four of the ten are positive words in the angriest reviews, and each one seems to fail for a different reason:

- **recommend, worth:** probably negated, as in "would not recommend" and "not worth the money". bing scores each word alone, so the "not" gets lost.
- **sweet:** a taste, not a feeling. "Too sweet" is a complaint.
- **love:** probably about the past or someone else, like "my dog used to love these".

I did a quick check on "recommend". At first, 16 of 33 one-star reviews that mention it (48%) had "not" or a word ending in "n't" right before it. Then I read some of the ones my check missed and found that my check was too narrow. "I CANNOT recommend it" was missed because of the capital letters and because "cannot" doesn't end in "n't". After I made the text lowercase and added "cannot" and "never", it was **21 of 34 (62%)**. So most of the time, "recommend" in a 1-star review means the opposite of what bing scores it as. This is the reason I tried bigrams next.

### AFINN

AFINN scores words from -5 to +5 instead of just positive or negative, so it also shows how strong a word is.

| Stars | Average AFINN score |
| --- | --- |
| 1 | -0.19 |
| 2 | 0.29 |
| 3 | 0.73 |
| 4 | 1.08 |
| 5 | 1.32 |

AFINN agrees with bing on the direction: the score rises with every star. But AFINN reads reviews as more positive. Only 1-star reviews average below zero, and only barely. bing put 2-star reviews on the negative side (48% positive), while AFINN puts them on the positive side. Even 5-star reviews only average 1.32 on a scale that goes up to 5, because most reviews mix positive and negative words. So the two lexicons agree on the order, but not on where "neutral" is. One possible reason is that bing was built from product reviews, while AFINN was built from tweets.

### Testing it on single reviews

The averages above are across hundreds of reviews, and averages can hide a lot of mistakes. To test the method on single reviews, I scored each review by its average AFINN word score and read the most extreme ones. The three most negative-scoring reviews were rated **5, 5 and 3 stars**, not 1 star:

- **5 stars, cat grass:** the plants "died" after the reviewer's cats ate all of it. The negative words describe what happened to the grass, not how the reviewer felt.
- **3 stars, dog food:** "loose stool" and "allergy", but the reviewer says the food was high quality and not to blame.
- **5 stars:** "Who gives a damn about cans?" Casual swearing in a happy review. It also says "What's not to like?", which is positive, but the negation gets lost.

These reviews scored as whole numbers like -4 and -3, which means only one or two AFINN words matched, so one strong word decided the whole score. Averaging works badly for reviews with only a few sentiment words.

Cross-validation doesn't apply to the lexicon methods, because bing and AFINN are fixed word lists and don't learn anything from my data. Reading actual reviews was my way of testing them.

## 5. Bigrams

The most common word pairs at first were all stop words ("of the", "in the", "it is"), so I split each pair into two columns and removed pairs with a stop word in them. That left real phrases: gluten free (155), green tea (107), highly recommend (107), grocery store (103), dog food (97) and peanut butter (96). Bigrams keep names together that single words split apart; "green tea" tells you more than "green" and "tea" on their own. This step is also where I found the HTML links from the cleaning section.

### Negations

This was the main reason for using bigrams. I made the bigrams from the original text, not from my cleaned word table, because "not" is a stop word and would have been removed. Then I found every pair where the first word is a negation (not, no, never, without, cannot, or anything ending in "n't") and the second word is in AFINN. There were 331 different pairs.

To measure how much each pair throws off the scores, I multiplied how many times it was used by the AFINN score of the second word.

![Negation flips sentiment in both directions](negated_words.png)

| Pair | AFINN score of 2nd word | Times used | Points pushed the wrong way |
| --- | --- | --- | --- |
| don't like | +2 | 83 | +166 |
| not like | +2 | 68 | +136 |
| not bad | -3 | 24 | -72 |
| didn't like | +2 | 29 | +58 |
| not good | +3 | 19 | +57 |
| not bitter | -2 | 24 | -48 |
| no problem | -2 | 21 | -42 |
| not worth | +2 | 19 | +38 |
| not recommend | +2 | 18 | +36 |
| not great | +3 | 12 | +36 |

- **"Like" is the biggest problem.** "Don't like", "not like" and "didn't like" together add 360 points of fake positivity.
- **Negation goes wrong in both directions.** "Not bad", "no problem" and "not bitter" are compliments that get scored as complaints. "Not bitter" is a food-specific one: it's praise for coffee or tea.
- **Overall it makes reviews look happier.** 11 of the top 15 pairs push scores toward positive, and those bars are bigger. That fits 1-star reviews still being 37% positive words in bing.
- **It helps explain the AFINN result.** Negation makes angry reviews look happier and happy reviews look sadder, which squeezes the scores toward the middle.
- **It confirms the spot check.** "Not worth" and "not recommend" are both in the top 10.

## 6. The model

### Setup

To predict each review's rating, I needed one row per review with its scores. For each of the 4,949 reviews I calculated:

- `afinn_score`: the average AFINN score of its words
- `pct_positive`: the share of its bing words that are positive
- `negated_score`: the total AFINN score of its negated words (so "don't like" adds +2 and "not bad" adds -3)

511 reviews (10%) had no AFINN words and 273 (6%) had no bing words. Only **852 reviews (17%)** had any negated sentiment word. A review with no sentiment words is neutral, so I filled in the missing values as 0 for AFINN and negation, and 0.5 for bing. Using 0 for bing would have meant "all negative words", which is wrong.

Before running the models, I predicted that adding the negation score would lower the model's error by about 5–10%. Negation clearly messes up the scores, but it only shows up in 17% of reviews.

### Results

I fit two linear models with `lm()`. Model 1 uses only single-word sentiment (`afinn_score + pct_positive`), and Model 2 adds `negated_score`. Then I tested both with 5-fold cross-validation using `caret`, so each model is scored on reviews it didn't learn from. I used the same `set.seed(42)` for both, so they were tested on the same splits.

| Model | Error (RMSE, stars) | Average miss (MAE, stars) | R² |
| --- | --- | --- | --- |
| Always guess 5 stars | 1.559 | | |
| Always guess the average (4.16) | about 1.32 | | 0 |
| Model 1: AFINN + bing | 1.215 | 0.938 | 0.149 |
| Model 2: + negation | 1.197 | 0.918 | 0.174 |

- **Sentiment helps, but not by a lot.** Model 1 misses by 22% less than always guessing 5 stars, and by about 8% less than always guessing the average.
- **My prediction was too high.** Adding negation only lowered the error by 1.5% (and the average miss by 2.1%), not 5–10%. The reason is the one I gave: 83% of reviews don't have a negation, so they get no help from it.
- **The model learned to undo negation.** The coefficient for `negated_score` is -0.22 and statistically significant (p < 0.001). So each point of negated sentiment, like the +2 from "don't like", lowers the predicted rating. The model is correcting the mistake I found in the bigram step.
- **No overfitting.** The cross-validated numbers are almost exactly the same as the numbers on the training data (1.215 and 1.197), so the models work just as well on reviews they haven't seen.
- **The improvement is small but consistent.** It's about the same size as the variation between folds, so I checked each fold. Model 2 had a lower error than Model 1 in all 5 folds.

## Conclusion

The words in a review can predict its star rating, but only partly. On average the model misses by about 0.9 stars, and it explains only about 17% of the variation in ratings. Each method showed a weakness that the next one tested: word frequency showed that most words describe the topic and not the opinion; sentiment showed that opinion words are noisy and pointed to negation as one cause; bigrams measured the negation problem; and the model showed that fixing it helps a little, every time.

Some limits of what I did:

- Bigrams only catch a negation right before the word. They miss sentences like "I would never in a million years recommend this".
- Singular and plural forms are counted as different words ("dog" and "dogs", "problem" and "problems").
- Lexicons can't tell taste words from feelings ("sweet", "bitter"), or the reviewer's feelings from someone else's ("my dog used to love these").
