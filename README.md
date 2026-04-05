# Resume Q&A Assistant (Fine-Tuned LLM)

## Overview

This project fine-tunes a small language model (Flan-T5-Small) using LoRA (PEFT) to perform domain-specific question answering on resume data.

## Features

- Custom dataset with augmentation (~1100 samples)
- Fine-tuning using LoRA
- Evaluation using ROUGE and BLEU
- Base vs fine-tuned comparison
- Gradio demo for interactive Q&A

## Model Details

- Base Model: google/flan-t5-small
- Fine-tuning Method: LoRA (PEFT)

## Demo

The system is deployed using a Gradio interface.

Example queries:

- Who is Abhinav Tripathi?
- What is OrangeGPT?
- Who has higher CGPA?

(Screenshots included in report)

## How to Run

Install dependencies:
pip install -r requirements.txt

Run the app:
python app/gradio_app.py

## Key Insight

Fine-tuning significantly improves domain-specific accuracy compared to the base model.
