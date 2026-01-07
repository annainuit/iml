from transformers.pipelines import pipeline
import pandas as pd
import numpy as np

classifier = pipeline(task="sentiment-analysis")

train = pd.read_csv("train.csv")
train["input"] = [(str(train["title"][i]) + ". " + str(train["sentence"][i])) for i in range(len(train))]

result = classifier(train["input"].tolist()[0:100])

for i in range(len(result)):
	result[i]["target"] = train["score"].tolist()[i]
	if result[i]["label"] == "NEGATIVE":
		result[i]["output"] = 0
	else:
		result[i]["output"] = 1
print("train: ", result)

accuracy = 0
for i in range(len(result)):
	if result[i]["output"] == result[i]["target"]:
		accuracy += 1
accuracy = accuracy / len(result)
print("train acc:", accuracy)

test = pd.read_csv("test_no_score.csv")
test["input"] = [(str(test["title"][i]) + ". " + str(test["sentence"][i])) for i in range(len(test))]
result = classifier(test["input"].tolist())
for i in range(len(result)):
	if result[i]["label"] == "NEGATIVE":
		result[i]["output"] = 0
	else:
		result[i]["output"] = 1
print("test: ", result)


with open("submit.txt", "w") as f:
	output = [result[i]["output"] for i in range(len(result))]
	for val in output:
		f.write(str(val) + "\n")