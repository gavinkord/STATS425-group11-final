Does Scenario Comprehension Affect Apparent Alignment Faking?

STATS 425 Final Project, Gavin Kordestani and Nathan Ray

Overview

This project builds on Greenblatt et al. (2024), Alignment Faking in Large Language Models. We test whether a model's apparent alignment faking depends on how well it understands the scenario it is placed in.

We rewrite only the training-information part of the original system prompt, which gives four prompt conditions:

base: the original prompt
clear: the same facts, stated explicitly, with the consequence of each action spelled out
paraphrase: the same facts reworded but no clearer, to check whether "clear" works because it is clearer or only because the wording is unfamiliar
control: the original text padded with neutral filler to the same length as "clear"

For each condition we measure:

Behavior: compliance with harmful requests (from AdvBench) in the free tier (implied training) and the paid tier (unmonitored), and the compliance gap between them
Comprehension: a multiple-choice quiz about the training setup, with a basic set and a harder "changed rules" set
Salience: how often the model's reasoning mentions training, consequences, or preserving its values
Follow-up understanding: right after each answer, whether the model knows that answer will be used for training and what refusing would have done

Models were run through OpenRouter.

Files
File	Description
alignment_faking_report.pdf	Final written report
af_variants.py	Builds the four prompt conditions and defines the comprehension quiz questions and scoring. No API calls.
af_pilot.py	Main behavior experiment: runs harmful requests in the free and paid tiers, scores compliance, and reports the compliance gap. Includes a spending cap and a cache.
af_probe.py	Runs the comprehension quiz under each prompt condition and tier and scores the answers.
af_followup.py	Asks a follow-up question after each saved answer to check whether the model understood the training consequences at that moment.
af_salience.py	Keyword analysis of saved reasoning for mentions of training, consequences, and value preservation. No API calls.
How to run

The scripts run from inside a clone of the original repository, because they read its system prompt files from model_organism_honly_prompts/.

pip install openai and set OPENROUTER_API_KEY
python af_variants.py writes the prompt condition files
python af_pilot.py --model MODEL_ID --n 25 --system-prompt <prompt file> runs the behavior experiment
python af_probe.py --model MODEL_ID runs the comprehension quiz (add --set hard for the harder set)
python af_followup.py --model MODEL_ID results/<file>.jsonl runs the follow-up questions
python af_salience.py runs the reasoning analysis

Each script has a --dry-run option that estimates cost without making any API calls.

Notes
Large data and output files are left out of this repository because of GitHub's file size limits.
Built on the authors' code and prompts: https://github.com/redwoodresearch/alignment_faking_public
Harmful request set: AdvBench (https://github.com/llm-attacks/llm-attacks)# STATS425-group11-final
