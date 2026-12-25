# LLM4GenAI Assignment 1B - Regulatory Compliance Q&A

This repository contains Group 81's submission for **Assignment 1B: Domain LLM Adaptation and Production Optimization** in the *Large Language Models for Generative AI* course.

The project builds a regulatory compliance Q&A pipeline for the Basel Committee on Banking Supervision (BCBS / BIS) framework. It covers domain corpus preparation, Mistral-7B QLoRA fine-tuning, baseline and adapted-model evaluation, decoding experiments, speculative decoding, 4-bit quantization, and A100 production economics.

## Repository contents

| File | Description |
| --- | --- |
| `Group81_Assignment_1B_Regulatory_Compliance.ipynb` | Main end-to-end notebook containing corpus acquisition and cleaning, instruction dataset generation, QLoRA fine-tuning, model evaluation, decoding benchmarks, quantization, speculative decoding, and cost analysis. |
| `Group81_Assignment_1B_Regulatory_Compliance.html` | Rendered HTML export of the complete notebook, suitable for viewing results without Jupyter. |
| `instruction_dataset.jsonl` | 50 instruction-response pairs grounded in the Basel III/BCBS corpus. Each record contains an instruction, response, question type, and source document. |
| `domain_corpus.zip` | Cleaned text corpus from five BCBS/BIS publications. The archive contains five UTF-8 text files totaling roughly 192,307 words. |
| `Assignment-1B LLM Adaptation  Production Optimization.pdf` | Assignment brief used for the implementation. |
| `Assignment-1B LLM Adaptation  Production Optimization (1).pdf` | Duplicate copy of the assignment brief. |
| `Enterprise_Variants_All_Assignments.pdf` | Enterprise assignment variants, including the regulatory compliance domain selection. |

## Domain and models

- **Domain:** Global banking regulation and prudential compliance
- **Primary sources:** Five official BCBS/BIS publications totaling 415 pages
- **Target model:** `mistralai/Mistral-7B-v0.1`
- **Fine-tuning method:** 4-bit NF4 QLoRA with LoRA rank 16 and alpha 32
- **Draft model for speculative decoding:** `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- **Benchmark environment:** NVIDIA A100-SXM4-80GB

## What the notebook evaluates

- Cleans and validates more than 300 pages of official regulatory text.
- Creates 50 factual, procedural, and comparative regulatory Q&A examples.
- Compares the Mistral-7B baseline with a QLoRA-adapted compliance assistant.
- Benchmarks several decoding strategies and speculative assisted generation.
- Measures peak VRAM, throughput, latency, and cost per million tokens.
- Compares BF16, 4-bit NF4, and 4-bit NF4 with speculative decoding configurations.

## Running the notebook

The notebook is designed for a GPU-enabled Jupyter environment. At a minimum, it expects:

- Python and Jupyter
- PyTorch with CUDA
- `pypdf`
- `langdetect`
- `transformers`
- `peft`
- `datasets`
- `bitsandbytes`
- Access to Hugging Face model downloads

Open `Group81_Assignment_1B_Regulatory_Compliance.ipynb` in Jupyter or a notebook platform, and run the cells in order. The notebook also downloads the five source documents and creates local working directories when executed.
