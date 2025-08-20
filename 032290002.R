install.packages(c("tidyverse", "caret", "glmnet", "rsample", "recipes", "pROC"))
library(tidyverse)
library(caret)
library(glmnet)
library(rsample)
library(recipes)
library(pROC)


# Veriyi yükleme
deprem <- read_csv("significant_earthquakes.csv")


# Hedef Değişkeni (is_strong) Oluşturma
deprem <- deprem %>%
  mutate(is_strong = ifelse(mag >= 6.0, "Yes", "No")) %>%
  mutate(is_strong = factor(is_strong))


# Kullanılacak Değişkenleri Seçme
deprem_selected <- deprem %>%
  select(latitude, longitude, depth, nst, gap, dmin, is_strong)


# 1.4. Eksik Değer Kontrolü ve İşleme
# Eksik değerleri kontrol etme
colSums(is.na(deprem_selected))

# Eğer eksik değer varsa:
deprem_selected <- na.omit(deprem_selected)


# 1.5. Veriyi Eğitim ve Test Setlerine Ayırma
set.seed(123) # sabitlik için

split <- initial_split(deprem_selected, prop = 0.7, strata = is_strong)
train_data <- training(split)
test_data  <- testing(split)


# 1.6. Eğitim Setinde Standardizasyon
# Recipe ile preprocessing
rec <- recipe(is_strong ~ ., data = train_data) %>%
  step_center(all_numeric_predictors()) %>%
  step_scale(all_numeric_predictors()) %>%
  prep(training = train_data)

train_processed <- bake(rec, new_data = train_data)
test_processed  <- bake(rec, new_data = test_data)



# Lojistik Regresyon (Baseline Model)
# Eğitim
set.seed(123)

ctrl <- trainControl(
  method = "cv",
  number = 10,
  summaryFunction = twoClassSummary,
  classProbs = TRUE
)

log_model <- train(
  is_strong ~ ., 
  data = train_processed,
  method = "glm",
  family = "binomial",
  trControl = ctrl,
  metric = "ROC"
)


# 2.2. Test Üzerinde Değerlendirme
predictions_log <- predict(log_model, test_processed)
confusionMatrix(predictions_log, test_processed$is_strong)

probs_log <- predict(log_model, test_processed, type = "prob")
roc_log <- roc(response = test_processed$is_strong, predictor = probs_log$Yes)
auc(roc_log)




#Regularized (Düzenlileştirilmiş) Modeller: Ridge, Lasso, Elastic Net
# 3.1. Ridge (alpha = 0)
set.seed(123)

ridge_grid <- expand.grid(
  alpha = 0,
  lambda = 10^seq(-4, 1, length = 30)
)

ridge_model <- train(
  is_strong ~ ., 
  data = train_processed,
  method = "glmnet",
  trControl = ctrl,
  tuneGrid = ridge_grid,
  metric = "ROC"
)


# 3.2. Lasso (alpha = 1)
set.seed(123)

lasso_grid <- expand.grid(
  alpha = 1,
  lambda = 10^seq(-4, 1, length = 30)
)

lasso_model <- train(
  is_strong ~ ., 
  data = train_processed,
  method = "glmnet",
  trControl = ctrl,
  tuneGrid = lasso_grid,
  metric = "ROC"
)


# 3.3. Elastic Net (0 < alpha < 1)
set.seed(123)

elastic_grid <- expand.grid(
  alpha = seq(0.1, 0.9, by = 0.1),
  lambda = 10^seq(-4, 1, length = 30)
)

elastic_model <- train(
  is_strong ~ ., 
  data = train_processed,
  method = "glmnet",
  trControl = ctrl,
  tuneGrid = elastic_grid,
  metric = "ROC"
)



# 4. Karşılaştırma ve Yorumlama
# 4.1. Modelleri Kıyasla
results <- resamples(list(Logistic = log_model, Ridge = ridge_model, Lasso = lasso_model, ElasticNet = elastic_model))
summary(results)



# 4.2. En İyi Regularized Model Üzerinde Test
predictions_lasso <- predict(lasso_model, test_processed)
confusionMatrix(predictions_lasso, test_processed$is_strong)

probs_lasso <- predict(lasso_model, test_processed, type = "prob")
roc_lasso <- roc(response = test_processed$is_strong, predictor = probs_lasso$Yes)
auc(roc_lasso)



# 4.3. Lasso Katsayılarını İnceleme
coef(lasso_model$finalModel, lasso_model$bestTune$lambda)

