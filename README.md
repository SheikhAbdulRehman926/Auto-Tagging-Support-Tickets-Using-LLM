# Task 5: Auto Tagging Support Tickets Using LLM

## Objective
Automatically tag support tickets into categories using a large language model (LLM) with prompt engineering, fine-tuning, and few-shot learning techniques.

## Methodology / Approach

### Dataset
- **Source**: Free-text Support Ticket Dataset
- **Task**: Multi-class classification with top-3 tag ranking

### Steps
1. **Data Preparation**
   - Load and preprocess support ticket dataset
   - Analyze ticket categories and distribution
   - Prepare data for LLM processing

2. **Zero-Shot Learning**
   - Implement zero-shot classification using pre-trained LLM
   - Use prompt engineering for classification tasks
   - Evaluate zero-shot performance

3. **Few-Shot Learning**
   - Apply few-shot learning techniques to improve accuracy
   - Create examples and templates for few-shot prompting
   - Compare few-shot vs zero-shot performance

4. **Fine-tuning (Optional)**
   - Fine-tune LLM on support ticket dataset (if applicable)
   - Compare fine-tuned vs prompt-based approaches
   - Evaluate improvement in classification accuracy

5. **Multi-Class Prediction**
   - Output top 3 most probable tags per ticket
   - Implement ranking and probability scoring
   - Generate confidence scores for predictions

6. **Evaluation**
   - Compare zero-shot vs few-shot vs fine-tuned performance
   - Evaluate classification accuracy and F1-scores
   - Analyze top-3 tag prediction accuracy

## Skills Gained
- Prompt engineering
- LLM-based text classification
- Zero-shot and few-shot learning
- Multi-class prediction and ranking

## Repository Structure
```
Task5_Auto_Tagging_Support_Tickets/
├── README.md
├── requirements.txt
├── code/
│   └── (Jupyter Notebook / Python Script)
└── results/
    └── (Predictions, evaluation metrics, comparison reports)
```

## Key Results / Observations
*Results will be updated after implementation and evaluation*

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Prepare support ticket dataset
3. Run the notebook/script in the `code/` directory
4. Review comparison results between different approaches
