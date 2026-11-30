#install.packages("tidyverse")
#install.packages("tidytext")
#install.packages("textdata")
#install.packages("caret")
library(tidyverse)
library(tidytext)
library(textdata)
library(caret)

# ---- Load data ----
if (!file.exists("reviews_sample.csv")) {
  set.seed(42)
  read_csv("Reviews.csv", col_select = c(Score, Text)) %>%
    slice_sample(n = 5000) %>%
    write_csv("reviews_sample.csv")
}

reviews_raw <- read_csv("reviews_sample.csv", show_col_types = FALSE)
sum(duplicated(reviews_raw$Text))   # 51 duplicates

# Clean
reviews <- reviews_raw %>%
  distinct(Text, .keep_all = TRUE) %>%
  mutate(review_id = row_number(),
         Text = str_replace_all(Text, "<[^>]+>", " "))

# Star ratings
count(reviews, Score)

ggplot(reviews, aes(x = factor(Score))) +
  geom_bar() +
  labs(title = "Most reviews are 5 stars",
       x = "Star rating", y = "Number of reviews")

ggsave("star_distribution.png", width = 6, height = 4)
# Tokenize

custom_stop <- tibble(word = c("product", "amazon"))

tokens <- reviews %>%
  unnest_tokens(word, Text) %>%
  anti_join(stop_words, by = "word") %>%
  anti_join(custom_stop, by = "word") %>%
  filter(!str_detect(word, "^[0-9]+$"))

# Most common words overall per star
tokens %>%
  count(Score, word, sort = TRUE) %>%
  group_by(Score) %>%
  slice_max(n, n = 10) %>%
  ungroup() %>%
  print(n = 50)

#trying to figure out what dog is related to
reviews %>%
  filter(Score == 1, str_detect(Text, "dog")) %>%
  slice(1:3) %>%
  pull(Text)

# Sentiment: bing
bing_by_score <- tokens %>%
  inner_join(get_sentiments("bing"), by = "word") %>%
  group_by(Score) %>%
  summarise(pct_positive = mean(sentiment == "positive"))

bing_by_score

ggplot(bing_by_score, aes(x = factor(Score), y = pct_positive)) +
  geom_col() +
  labs(title = "Positive words rise with star rating",
       x = "Star rating", y = "Share of sentiment words that are positive")

ggsave("bing_by_score.png", width = 6, height = 4)

#what positive words are showing up in 1 star reviews
tokens %>%
  filter(Score == 1) %>%
  inner_join(get_sentiments("bing"), by = "word") %>%
  count(word, sentiment, sort = TRUE)

#how is it being used when not cancelled out
reviews %>%
  filter(Score == 1,
         str_detect(Text, "recommend"),
         !str_detect(Text, "(not|n't) recommend")) %>%
  slice(1:3) %>%
  pull(Text)

#fix missed negations
reviews %>%
  filter(Score == 1) %>%
  mutate(text_lower = str_to_lower(Text)) %>%
  summarise(
    recommend_total = sum(str_detect(text_lower, "recommend")),
    not_recommend   = sum(str_detect(text_lower, "(not|n't|cannot|never) recommend"))
  )

#check for stronger correlations with AFINN
afinn_by_score <- tokens %>%
  inner_join(get_sentiments("afinn"), by = "word") %>%
  group_by(Score) %>%
  summarise(avg_score = mean(value))

afinn_by_score

# check the extremes to verify results
review_afinn <- tokens %>%
  inner_join(get_sentiments("afinn"), by = "word") %>%
  group_by(review_id, Score) %>%
  summarise(afinn_score = mean(value), .groups = "drop")

review_afinn %>% arrange(afinn_score) %>% slice(1:3)
review_afinn %>% arrange(desc(afinn_score)) %>% slice(1:3)

# Read the reviews
reviews %>%
  filter(review_id %in% c(670, 47, 64)) %>%
  pull(Text)

# Bigrams
bigrams <- reviews %>%
  unnest_tokens(bigram, Text, token = "ngrams", n = 2)

bigrams %>%
  count(bigram, sort = TRUE)

bigrams_separated <- bigrams %>%
  separate(bigram, c("word1", "word2"), sep = " ")

bigrams_filtered <- bigrams_separated %>%
  filter(!word1 %in% stop_words$word,
         !word2 %in% stop_words$word,
         !str_detect(word1, "^[0-9]+$"),
         !str_detect(word2, "^[0-9]+$"))

bigrams_filtered %>%
  count(word1, word2, sort = TRUE)

# ---- Negated bigrams ----
negation_words <- c("not", "no", "never", "without", "cannot")

negated <- bigrams_separated %>%
  filter(word1 %in% negation_words | str_detect(word1, "n't$")) %>%
  inner_join(get_sentiments("afinn"), by = c("word2" = "word")) %>%
  count(word1, word2, value, sort = TRUE)

negated

negated %>%
  mutate(contribution = n * value) %>%
  arrange(desc(abs(contribution)))

#chart of which negated words throw off sentiment the most
negated %>%
  mutate(contribution = n * value,
         pair = paste(word1, word2)) %>%
  slice_max(abs(contribution), n = 15) %>%
  ggplot(aes(x = contribution, y = reorder(pair, contribution))) +
  geom_col() +
  labs(title = "Negation flips sentiment in both directions",
       x = "Points pushed the wrong way (times used × AFINN score)",
       y = NULL)

ggsave("negated_words.png", width = 7, height = 5)

#bing score per review
review_bing <- tokens %>%
  inner_join(get_sentiments("bing"), by = "word") %>%
  group_by(review_id) %>%
  summarise(pct_positive = mean(sentiment == "positive"), .groups = "drop")

#negated words per review
review_negations <- bigrams_separated %>%
  filter(word1 %in% negation_words | str_detect(word1, "n't$")) %>%
  inner_join(get_sentiments("afinn"), by = c("word2" = "word")) %>%
  group_by(review_id) %>%
  summarise(negated_score = sum(value), .groups = "drop")

#put it all together
review_scores <- reviews %>%
  select(review_id, Score) %>%
  left_join(review_afinn, by = c("review_id", "Score")) %>%
  left_join(review_bing, by = "review_id") %>%
  left_join(review_negations, by = "review_id")

summary(review_scores)

#fill in reviews with no sentiment words as neutral
review_scores <- review_scores %>%
  replace_na(list(afinn_score = 0,
                  pct_positive = 0.5,
                  negated_score = 0))

summary(review_scores)

#baseline: how far off is always guessing 5 stars
baseline_rmse <- sqrt(mean((review_scores$Score - 5)^2))
baseline_rmse

#model 1: single-word sentiment only
model1 <- lm(Score ~ afinn_score + pct_positive, data = review_scores)
summary(model1)

#model 2: add the negation score
model2 <- lm(Score ~ afinn_score + pct_positive + negated_score, data = review_scores)
summary(model2)

#cross-validation: test both models on reviews they didn't train on
ctrl <- trainControl(method = "cv", number = 5)

set.seed(42)
cv_model1 <- train(Score ~ afinn_score + pct_positive,
                   data = review_scores, method = "lm", trControl = ctrl)

set.seed(42)
cv_model2 <- train(Score ~ afinn_score + pct_positive + negated_score,
                   data = review_scores, method = "lm", trControl = ctrl)

cv_model1$results
cv_model2$results

#did model 2 beat model 1 in every fold?
tibble(fold = cv_model1$resample$Resample,
       model1_rmse = cv_model1$resample$RMSE,
       model2_rmse = cv_model2$resample$RMSE) %>%
  mutate(model2_better = model2_rmse < model1_rmse)