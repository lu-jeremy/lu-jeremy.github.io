---
permalink: /
title: ""
author_profile: false
classes:
  - home
redirect_from: 
  - /about/
  - /about.html
---

{% include base_path %}
{% assign pubs = site.publications | sort: "date" | reverse %}
{% comment %} Citation number of the SJD paper: its position in the list below, so it stays right when papers are added. {% endcomment %}
{% for post in pubs %}{% if post.id contains "sticky-jump-diffusions" %}{% assign sjd_num = forloop.index %}{% assign sjd_id = post.id | slugify %}{% endif %}{% endfor %}

<div class="about">
  <div class="about__text">
    <h1 class="about__name">Jeremy Lu</h1>

    <p>I am a final-year undergraduate student at Purdue University in Computer Science Honors, Statistics, and Mathematics.</p>

    <p>My broad research goal is to build cognitive processes such as reasoning and metacognition into machines through principled dynamical systems, and to understand their properties, such as creativity and generalization. My research spans probabilistic machine learning (e.g., generative modeling, variational inference, measure transport) and diffusion language models <a href="#pub-{{ sjd_id }}" title="Sticky Jump Diffusions, NeurIPS 2026">[{{ sjd_num }}]</a>. More recently, I have been interested in flow maps for language, recursive reasoning, and adaptive computation time.</p>

    <p>I interned at Amazon Artificial General Intelligence (AGI) a few times and also contributed some multi-agent robot learning algorithms to the <a href="https://corallab.net/">CoRAL Lab</a>.</p>

    <p class="about__links">
      lu1008 (at) purdue (dot) edu
      <span class="sep">/</span> <a href="https://scholar.google.com/citations?user=1lFsfhkAAAAJ&hl=en">Google Scholar</a>
      <span class="sep">/</span> <a href="https://github.com/lu-jeremy">GitHub</a>
      <span class="sep">/</span> <a href="https://www.linkedin.com/in/lu-jeremy">LinkedIn</a>
    </p>
  </div>
  <img class="about__photo" src="{{ base_path }}/images/headshot.jpg" alt="Jeremy Lu">
</div>

<h2>News</h2>
<ul class="news">
  <li><span class="news__date">Dec 2026</span><span>Presenting <em>Sticky Jump Diffusions</em> at NeurIPS 2026 in Atlanta!</span></li>
  <li><span class="news__date">Sep 2026</span><span><em>Sticky Jump Diffusions</em> was accepted at NeurIPS 2026.</span></li>
  <li><span class="news__date">Jul 2026</span><span>Our preprint <a href="https://arxiv.org/abs/2607.10951"><em>Sticky Jump Diffusions</em></a> is out on arXiv.</span></li>
  <li><span class="news__date">May 2026</span><span>Started another internship at Amazon AGI in Sunnyvale, CA.</span></li>
  <li><span class="news__date">Jan 2026</span><span><em>Graphs-of-Constraints MPC</em> was accepted at ICRA 2026.</span></li>
  <li><span class="news__date">May 2025</span><span>Started an internship at Amazon AGI in Sunnyvale, CA.</span></li>
</ul>

<h2>Publications</h2>
<div class="publications">
{% for post in pubs %}
  {% include pub-entry.html pub=post num=forloop.index %}
{% endfor %}
</div>
