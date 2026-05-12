import time
from datasets import Dataset

from rag_pipeline import build_rag_chain

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

rag_chain = build_rag_chain()

data = {
    "question": [
        "What is Artificial Intelligence?",
        "How does machine learning differ from rule-based systems?",
        "What is NLP?",
        "What is computer vision?",
        "What are the risks of AI?"
    ],
    "ground_truth": [
        # From your document (paragraph 1-2)
        "AI refers to the ability of machines to perform tasks that typically require human intelligence, such as learning, reasoning, problem-solving, understanding language, and making decisions. AI works by using data and algorithms, with machines trained on large amounts of data to recognize patterns and make predictions.",
        
        # From your document (comparing rule-based vs ML)
        "Machine learning differs from rule-based systems because ML systems learn from examples rather than being explicitly programmed with rules. Rule-based systems are fragile and fail when situations change, while ML systems learn representations of data and can generalize to new, unseen data.",
        
        # From your document (NLP section)
        "NLP (Natural Language Processing) enables machines to understand, interpret, and generate human language. It is the technology behind chatbots, translation tools, and virtual assistants.",
        
        # From your document (computer vision section)
        "Computer vision allows machines to interpret and analyze visual information from the world, such as images and videos. These technologies are widely used in fields like healthcare, security, and autonomous driving.",
        
        # From your document (challenges section)
                "Risks of AI include job displacement as AI replaces human workers in repetitive tasks, bias in AI systems from biased training data leading to unfair outcomes, privacy concerns from collection of personal data, misuse such as deepfakes or cyberattacks, and lack of true understanding as AI operates on patterns not genuine comprehension."
    ]
}
questions = data["question"]
ground_truths = data["ground_truth"]

# =========================
# 10. BUILD EVALUATION DATASET
# =========================
dataset_dict = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": []
}

for q, gt in zip(questions, ground_truths):

    result = rag_chain.invoke(q)

    answer = result["answer"]
    contexts = [doc.page_content for doc in result["contexts"][:3]]

    dataset_dict["question"].append(q)
    dataset_dict["answer"].append(answer)
    dataset_dict["contexts"].append(contexts)
    dataset_dict["ground_truth"].append(gt)

    time.sleep(2)   # prevent API crash

dataset = Dataset.from_dict(dataset_dict)




# =========================
# 11. RAGAS EVALUATION
# =========================

ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

result = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

print(result)