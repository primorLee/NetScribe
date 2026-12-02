<p align="center">
  <img src="assets/netscribe_logo.png" height="100" alt="NetScribe">
</p>

<h2 align="center">Write the Network, Not the Code: Vision-Language Models that Write Visual Manipulation Policies</h2>

<p align="center">
  Wenzhen Li<sup>1,2,*,†</sup> · Haojian Huang<sup>3,*</sup> · Xiaofang Wu<sup>4,*</sup> · Chenxu Zhang<sup>5</sup> · Yunlong Jia<sup>6</sup> ·
  Weitao Ma<sup>7</sup> · Xinjie Zhi<sup>8</sup> · Peiwen Wu<sup>8</sup> · Ming Li<sup>9</sup> · Dongfu Yin<sup>10,†</sup>
</p>

<p align="center">
  <sup>1</sup>University of Macau · <sup>2</sup>Qwen Team, Alibaba Group · <sup>3</sup>The University of Hong Kong · <sup>4</sup>Hunan University ·
  <sup>5</sup>Imperial College London · <sup>6</sup>University of Southern California · <sup>7</sup>City University of Hong Kong (Dongguan) ·
  <sup>8</sup>Southern University of Science and Technology · <sup>9</sup>The Hong Kong University of Science and Technology ·
  <sup>10</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ)
  <br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author · Project lead: Wenzhen Li
</p>

<p align="center">
  <a href="https://primorlee.github.io/NetScribe/"><b>Project Page</b></a> ·
  <b>arXiv</b> (coming soon) ·
  <a href="https://huggingface.co/wenqqqq/NetScribe"><b>Weights</b></a> ·
  <a href="https://huggingface.co/datasets/wenqqqq/NetScribe"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="NetScribe writes policy networks for manipulation tasks it has never seen">
</p>

**NetScribe** is a vision-language model that takes a language instruction and a few scene images and writes, token by
token, a small set of weights; added to a base network shared by all tasks, they yield a closed-loop visual policy for
the new task, with no further training. It is trained on expert networks produced by an automatic factory
(LLM-written scripted controller, DAgger, PPO, distillation into the writable format). On Meta-World, ManiSkill3 and
RoboDojo, written networks reach 93.2% success on seen tasks and 29.2% zero-shot on unseen tasks.

## Release plan

- [x] Project page
- [ ] arXiv paper
- [ ] Writer and expert-factory code
- [x] State expert networks, 3,791 so far ([Hugging Face](https://huggingface.co/wenqqqq/NetScribe/tree/main/experts/state))
- [ ] Vision-based expert networks and writer weights
- [ ] Data

## Citation

```bibtex
@article{li2026netscribe,
  title   = {Write the Network, Not the Code: Vision-Language Models
             that Write Visual Manipulation Policies},
  author  = {Li, Wenzhen and Huang, Haojian and Wu, Xiaofang and Zhang, Chenxu
             and Jia, Yunlong and Ma, Weitao and Zhi, Xinjie and Wu, Peiwen
             and Li, Ming and Yin, Dongfu},
  journal = {arXiv preprint},
  year    = {2026}
}
```
