---
layout: about
title: About
permalink: /
subtitle: M.Sc. in Artificial Intelligence and Machine Learning, TU Darmstadt · Student Research Assistant, DFKI

profile:
  align: right
  image: ansh-prakash.webp
  image_circular: false

selected_papers: true
social: false

announcements:
  enabled: true
  scrollable: false
  limit: 5

latest_posts:
  enabled: true
  scrollable: false
  limit: 3
---

{% assign contacts = site.data.socials %}
[GitHub](https://github.com/{{ contacts.github_username }}) · [LinkedIn](https://www.linkedin.com/in/{{ contacts.linkedin_username }}/) · [Google Scholar](https://scholar.google.com/citations?user={{ contacts.scholar_userid }}){% if contacts.email != blank %} · [Email](mailto:{{ contacts.email }}){% endif %}

I’m interested in reinforcement learning and its applications in robotics. My research asks how robots can learn to plan and execute a sequence of movements from a single decision. I study this question using movement primitives and off-policy reinforcement learning.

At DFKI, I work on teaching a humanoid robot to skateboard without vision. Before moving to Darmstadt, I studied computer science at IIT Delhi and worked as a data engineer at Samsung R&D Institute India.
