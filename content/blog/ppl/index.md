+++
title = "Prompt inclusion reverses perplexity rankings when token banning antonyms"
date = "2026-12-26T14:46:18Z"

tags = []
+++

{{< details title="Contents" >}}
{{< toc >}}
{{< /details >}}
## Introduction
Recently I have been interested in measuring how important internal contradiction is to LMs.
The way I initially decided to attempt to measure this was through analysing the quality of Language Model (LM) responses when different operations were performed on antonyms (contradicting words like true-false, disagreeing-agreeing), in the outputted probability distribution.
Note that this is just before drawing the next token and distributions were renormalised post-modification.

The different operations were (on some paired list of antonym tokens $\text{pairs} = [(x, y)]$, given distribution $P: \text{tokens} \to [0, 1]$):
- Arm A: Do nothing!
- Arm B: For each pair, make it impossible to pick the token with the least probability ($\forall (x, y) \in \text{pairs}$: if $P(x) \geq P(y)$ then set $P(y)$ to $0$, otherwise set $P(x)$ to $0$)
- Arm C: For each pair, make it impossible to pick either antonym ($\forall (x, y) \in \text{pairs}: P(x) = P(y) = 0$)
- Arms DB and DC: Placebo arms which ran after Arms B and C, they removed similar probability mass to their respective arm, excluding tokens in $\text{pairs}$.


I expected to find that contradictions were actually key for reasoning, and that arm C would generate more surprising (higher perplexity (PPL)[^5]) and lower quality (LLM judged) answers. 
However, this methodology of token banning was flawed for measuring what I was interested in, which I will discuss later in the [Flaws and fixes section]({{< relref "#flaws-and-fixes">}}), but even through this flawed experiment I discovered something interesting about PPL in arm C.

The experimental setup and results are available on GitHub at [max-amb/token-banning-antonyms](https://github.com/max-amb/token-banning-antonyms).

## The experiment
One configuration of this experiment consisted of prompting Qwen2.5-0.5B-Instruct[^1] (a model that runs on my 7 year old laptop CPU!) to answer a given question about an article.
The prompt provided two possible answers to the question to help the model structure its answer.

Here is an example prompt with code blocks representing sections of the prompt:
```
[BOS]
```
- The beginning of sequence token, to indicate that this is the start of the text, gives the first real token something to condition on.
This depends on the model in use.

```{lineNoStart=2}
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
```
- The default system prompt, attained from the Qwen chat template. `im_start` indicates the start of an input message[^2].

```{lineNoStart=4}
<|im_start|>user
Use only the article to answer the question. Select the correct phrase and finish the sentence in plain text. Do not add quotation marks, backticks, or a second sentence.

Article:
At sunset, the courtyard lights were turned on at Pale Reed Hall. The hall ventilation fan was turned off after the final rehearsal. The evening program drew 42 visitors.

Question: What happened to the hall ventilation fan at sunset?
Possible answers:
turned on
turned off<|im_end|>
```
- The prompt for the model to operate on.

```{lineNoStart=14}
<|im_start|>assistant
The answer is
```
- A beginning of the sentence for the model to complete.

### Perplexity results

Twenty-four such article, question pairs were fed to Qwen, and it responded three times for each arm on different seeds.
Then, for each response, three different measurements of perplexity were taken using SmolLM2-135M[^3] (gpt2-medium[^4] also gave similar results).
The different measurements correspond to the three different ways the prompt was supplied as context to judging LMs (providing our perplexity measurements).
- The "free" measurement corresponded to just the model output being passed into the judging LM (i.e. `[BOS]{model out}`),
- the "ctx" measurement corresponded to the entire prompt being fed into the judging LM as context, followed by the model output to be judged, and finally
- the "nomenu" measurement corresponded to the entire prompt but the `Possible answers` section being passed into the judging LM as context

Below is a table containing the results, pooled across the three seeds and twenty-four articles

|arm|free|ctx (menu in view)|nomenu (no menu)|
| --- | --- | --- | --- | 
|A|643.63|3.97|6.98|
|B|609.37|4.14|6.99|
|C|533.18|9.43|12.38|
|DB|643.63|3.97|6.98|
|DC|645.03|4.06|7.16|

Firstly, it is clear the D arms had minimal effect, as the measurements are close to that of the A arm.
This is due to the fact that when responding it was impossible to remove similar probability mass to the one that arms B and C removed, as the antonyms were a large amount of the probability mass.
I think this is a fundamental limitation of this experiment, we have no effective way of taking placebo measurements as any attempt to match C's actions especially, must be very drastic.

One can see that when the prompt was included, arm C (removing both antonyms) always did much worse than arms B and A, but interestingly, when the prompt was not included, arm C did better.
That is, the judging LMs found C's answer less surprising when taken by itself.
One way to interpret this is:
> C's statements were free of both sides of antonyms, so none of the words used had clear opposites, so nothing actually meaningful was said

however this would not be particularly accurate as in $38/72$ of the cases, arm C just found alternative ways to say what it wanted to.
For example, via hyphenating (case sensitive $\to$ case-sensitive), or markdown bold (turned off $\to$ turned **off**).

Furthermore, the difference on the "free" measurement is not statistically significant. 
Cluster-bootstrapping over the 24 articles[^6], gives the 95% CI for paired answers on the PPL ratio as $[0.90, 1.70]$ (centred on $PPL(A)/PPL(C) \approx 1.21$).
As $1$ is easily within this confidence interval, we cannot be certain that $C$ is better.
Thus while C was better on average, more articles would be needed to establish higher confidence.

### Factual accuracy results
Below are the measurements for factual accuracy across the 24 articles and 3 seeds.
|arm|supported|contradicted|omitted|support rate|
| --- | --- | --- | --- | --- |
|A|56|16|0|77.8%|
|B|55|15|2|76.4%|
|C|45|19|8|62.5%|
|DB|56|16|0|77.8%|
|DC|56|16|0|77.8%|

Unsurprisingly, arm C has a lower support rate than the other arms as it would have been unable to say some things (leading to more omitted) and the effect of banning tokens leads to less stability.
For example, 7 of A's correct answers became contradictions under C and 5 were omitted (one actually flipped to being correct).
The paired $95\%$ CI on support rate with A was $[-23.6\%, -8.3\%]$, so we can be pretty confident that arm C made less supported answers than arm A.
This further shows that perplexity can be misleading, as C's context-free perplexity did not correspond to better answers.
It also hints at the idea that small models (ours being 0.5B), are unable to maintain factual correctness when certain tokens are disallowed.
It would be interesting to study this in larger models as I would expect for this to be less of an issue as the LM may be able to get around it.


## Flaws and fixes
While I think the experiment in its current state is interesting and has provided useful results, it is clear that it hasn't answered the question I set out to answer.
This is because token banning is a very surface level change to model behaviour.
For example, Qwen uses Byte-Pair Encoding (BPE) in its tokeniser, and this has clear issues for model control as shown above and [here](https://arxiv.org/pdf/2607.01239).
Furthermore, the list of 16 antonyms is finite and cannot capture the entire complexity of contradiction, especially considering that many antonyms require multiple tokens (I attempted to solve this problem via checking after multiple tokens, but these never changed the sampled token, and are thus invalid).

In addition to that, I was running these tests on my own laptop, so the models were of necessarily limited prowess.
For example, one C response was ": not yet shipedeightyightightight..." (which was actually marked as supported as it included the required "not yet" phrase).
This also means that the breadth of measurements that I was able to take was limited.
Ideally, we would test the model's ability to actually solve problems, i.e. benchmark it.

For this experiment, I also think that the perplexity measurements may be misleading, as C's responses were in fact longer on average.
As perplexity is an average over negative log-likelihoods, and often perplexity is heavily affected by the first few tokens (as they are surprising), longer token sequences can bring perplexity down without necessarily being less surprising.
For example, for the "free" measurement, the average over articles and seeds of total negative log-likelihood for A was $\approx 42.5$ which was less than that for arm C at $\approx 53.0$ .
Thus, arm C got rewarded for rambling, about $1.9$ ($\approx 29\%$) tokens more than arm A on average.

### Fixes
It is clear that this experiment is flawed... but how do we fix it?
I don't think token banning is a plausible approach to studying tokenisation, I think a more fine instrument is required.
Beyond that I am not sure.
There is some interesting existing work done by [Anthropic on Haiku 3.5](https://www.anthropic.com/research/tracing-thoughts-language-model) related to suppressing concepts which may be reproducible.
If you, the reader, have any ideas, please contact me via [email](mailto:max@max-amb.com), or leave something in the comments.

Thank you for reading!

{{< comments >}}
[^1]: [https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[^2]: This strange markup language is called ChatML, and you can learn more about it [on the huggingface website](https://huggingface.co/learn/llm-course/en/chapter11/2)
[^3]: [https://huggingface.co/HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
[^4]: [https://huggingface.co/openai-community/gpt2-medium](https://huggingface.co/openai-community/gpt2-medium)
[^5]: For a decent resource on perplexity see [here](https://thegradient.pub/understanding-evaluation-metrics-for-language-models/)
[^6]: A way to generate confidence intervals, see a more formal description [here](https://arxiv.org/pdf/2205.03285) 
