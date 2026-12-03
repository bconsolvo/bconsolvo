## About Me
<p align="center">
<a href="https://www.linkedin.com/in/bconsolvo/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
<a href="https://medium.com/@benjamin.consolvo"><img src="https://img.shields.io/badge/Medium-00AB6C?logo=medium&logoColor=white" alt="Medium"/></a>
<a href="https://huggingface.co/bconsolvo"><img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face"/></a>
<a href="https://www.kaggle.com/bconsolvo"><img src="https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle"/></a>
<a href="https://www.reddit.com/user/bconsolvo"><img src="https://img.shields.io/badge/Reddit-FF4500?logo=reddit&logoColor=white" alt="Reddit"/></a>
<a href="https://stackoverflow.com/users/12363294/bconsolvo"><img src="https://img.shields.io/badge/Stack%20Overflow-F58025?logo=stackoverflow&logoColor=white" alt="Stack Overflow"/></a>
<a href="https://twitter.com/bpconsolvo"><img src="https://img.shields.io/badge/X-000000?logo=x&logoColor=white" alt="X"/></a>
<a href="https://scholar.google.com/citations?hl=en&user=1GJmQsYAAAAJ&view_op=list_works&sortby=pubdate"><img src="https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=white" alt="Google Scholar"/></a>
</p>

<!--- 
Quora <a href="https://www.quora.com/profile/Benjamin-Consolvo" target="Quora"> <img src="https://upload.wikimedia.org/wikipedia/commons/9/91/Quora_logo_2015.svg" height="20"/></a> | 
Twitch <a href="https://www.twitch.tv/silvosjehoaddah" target="Twitch"> <img src="https://upload.wikimedia.org/wikipedia/commons/2/26/Twitch_logo.svg" height="20"/></a> |
GitHub <a href="https://www.github.com/bconsolvo" target="GitHub"> <img src="https://upload.wikimedia.org/wikipedia/commons/2/29/GitHub_logo_2013.svg" height="20"/></a> |
--->

Hello! I am an AI Engineer. I enjoy building cutting-edge agentic AI, GenAI, LLM, and computer vision solutions across multiple industries. I have experience in AI code development, cybersecurity, and the energy industry. You can find samples of my work here through the links provided to publications, videos, code, and articles.

*******
## Contributions
- [Videos](#videos) - Technical talks on agentic AI, LLMs, AMD hardware, and computer vision.
- [Articles](#articles) - Published guides on agentic AI, LLMs, stable diffusion, and quantization.
- [Conference Talks](#conference-talks) - Talks at KubeCon, PyTorch, and other conferences.
- [Formal Publications](#formal-publications) - Peer-reviewed research in deep learning and geophysics.
- [Hugging Face Contributions](#hugging-face-contributions) - Model cards, collections, spaces, and articles.
- [Kaggle Contributions](#kaggle-contributions) - Python notebooks on NLP, deep learning, and platform hardware.
- [GitHub Activity](#github-activity) - Lead engineer on AMD Playbooks and other contributions.
- [Podcasts](#podcasts) - Guest on Practical AI and Code Together.
- [Work Experience](#work-experience) - AI engineering at AMD and Intel.
- [Education](#education) - Degrees in geophysics, education, and mathematics.
- [Contact](#contact) - How to reach me.


*******
## Videos
Examples of my recorded technical content, covering topics like distributed fine-tuning of LLMs in the cloud, using neural networks and PyTorch for computer vision tasks, Kubernetes, and Kubeflow. 

| Link | Description | Views | 
| ----------- | ----------- | - | 
| All Videos Views | Views across all YouTube content, updated weekly. | 1,440,318 |
| [Running Hermes Agent Locally with Lemonade Server](https://youtu.be/yfzw4tOq8I0) [![hermeslemonade](images/AMD-Playbooks_04-hermes-lemonade-server.png)](https://youtu.be/yfzw4tOq8I0) | In this AMD Playbook, we build an AI agent that runs entirely on a local AI PC. Hermes Agent from Nous Research provides the agent loop, persistent memory, skills, and a messaging gateway; Lemonade Server runs Qwen3.6-35B-A3B on your own GPU and exposes it through an OpenAI-compatible API. The result is an agent you can message from Discord that works on your own machine, with no cloud API and no per-token cost. We showcase the Hermes Agent, a highly autonomous agent that can run tools, including running shell commands, writing files, and doing web research. We're running on an HP laptop with an AMD Ryzen™ AI Max+ processor and 128 GB of unified memory, on Windows. Hermes runs inside WSL while Lemonade runs natively on Windows for GPU acceleration. This playbook also supports AMD Ryzen™ AI 300 series, AMD Radeon™ RX 7900 XT, RX 9070 XT, and AMD Radeon™ AI PRO R9700, on Windows and Linux. | 55 |
| [Automating Workflows with n8n and Local LLMs](https://youtu.be/B965jxZl2hc) [![n8nlocalllms](images/AMD-Playbooks_02-n8n-automation-gpt-oss.png)](https://youtu.be/B965jxZl2hc) | This AMD Playbook showcases an AI-powered news summarizer using n8n, the visual workflow automation platform, with a local model served by Lemonade. The workflow pulls headlines from an RSS feed and writes a structured summary — with no API keys, no per-run cost, and no data leaving the machine. n8n includes a native Lemonade Chat Model node, so there is no glue code to write. We're running on an HP laptop with an AMD Ryzen™ AI Max+ processor and 128 GB of unified memory, on Windows, using GPT-OSS-120B. The playbook also supports AMD Ryzen™ AI 300 series, AMD Radeon™ RX 7900 XT, RX 9070 XT, and R9700. | 50 |
| [Running and Serving LLMs with LM Studio](https://youtu.be/CRBqJiC3QU0) [![lmstudio](images/AMD-Playbooks_03-lmstudio-rocm-llms.png)](https://youtu.be/CRBqJiC3QU0) | In this AMD Playbook, we run GPT-OSS-120B entirely locally, then serve it through an OpenAI-compatible endpoint so your own code can call it. No account and no API key, and once the model is downloaded, nothing leaves the machine. We also show where to switch LM Studio between its Vulkan and AMD ROCm™ software runtimes. We're running on an HP laptop with an AMD Ryzen™ AI Max+ processor and 128 GB of unified memory, on Windows, using GPT-OSS-120B. This playbook also supports AMD Ryzen™ AI 300 series, AMD Radeon™ RX 7900 XT, RX 9070 XT, and R9700. | 19 |
| [Running LLMs on PyTorch with AMD ROCm™ Software](https://youtu.be/wHNg8kpZXjw) [![pytorchrocm](images/AMD-Playbooks_01-pytorch-rocm-llms.png)](https://youtu.be/wHNg8kpZXjw) | This AMD Playbook runs the OpenAI open-source GPT-OSS-20B model using PyTorch built against the AMD ROCm™ software platform. We create a virtual environment, install the ROCm build of PyTorch for the right graphics architecture, confirm the GPU is visible to PyTorch, and then build a working document summarizer. We're running on an HP ZBook Ultra G1a 14" with an AMD Ryzen™ AI Max+ PRO 395 processor and AMD Radeon™ 8060S GPU (gfx1151), 128 GB of unified memory, on Windows 11, using [openai/gpt-oss-20b](https://hf.co/openai/gpt-oss-20b). This playbook also supports AMD Ryzen™ AI 300 series, AMD Radeon™ RX 7900 XT, RX 9070 XT, and R9700. | 61 |
| [Ask the Experts Session #6: Inside AMD AI Playbooks](https://youtu.be/LXkF3AzqwqQ?t=3s) [![askexperts6](https://img.youtube.com/vi/LXkF3AzqwqQ/maxresdefault.jpg)](https://youtu.be/LXkF3AzqwqQ?t=3s) | AMD AI Playbooks provide step-by-step guidance for building AI applications on AMD hardware. This session covers the full playbook portfolio, a live walkthrough of one workflow, our nightly regression testing strategy, AI experiences optimized for AMD Ryzen™ AI Max+ and upcoming plans for broader support. | 708 |
| [Building Cloud Native Agentic Workflows on Kubernetes for Preventative Healthcare - Benjamin Consolvo & Daron Yöndem](https://youtu.be/HYgxGUrdtik?si=Tq0cIwwLMTQ_AoFU) [![image](https://img.youtube.com/vi/HYgxGUrdtik/maxresdefault.jpg)](https://youtu.be/HYgxGUrdtik?si=Tq0cIwwLMTQ_AoFU)| Modern preventative-care programs need to reach thousands of patients without drowning clinicians in manual outreach. In this session we show how an open-source, cloud-native stack (including Kubernetes, APISIX, and Prometheus), and the AutoGen multi-agent framework, automates the entire loop: (1) defining U.S. Preventive Services Task Force screening criteria, (2) filtering patient records, and (3) generating personalized emails via OSS LLMs (Llama 3 & DeepSeek-R1) served behind an OpenAI-compatible API on K8s-native AI accelerators. We’ll dissect the YAML and Helm chart flows that keep model endpoints, agents, and the Streamlit front end deployed. Attendees will learn how to: build the model inference endpoint orchestration layers with K8s and Helm charts; manage API traffic and authentication with APISIX (built on NGINX and etcd); stitch agents together with async Python; and oversee monitoring and observability with Prometheus and Grafana.| 141 |
| [Building AI Agents with MCP and LangChain](https://youtu.be/4LcWzuiVqbg?si=b2ARwNtRVTRvnjaI) [![langchain](images/Intel-AI-Essentials_5.png)](https://youtu.be/4LcWzuiVqbg?si=b2ARwNtRVTRvnjaI) | Build your own AI agentic workflow with Langchain, LangGraph, and MCP. You can get started with an MCP math server and an MCP weather server and equip your agents with those tools. Leverage LLM models from the Llama and DeepSeek families. You can bring your own OpenAI-compatible API key and model endpoint to get started, or use the endpoints hosted on Intel Gaudi accelerators or Intel Xeon CPUs. | 356,035 |
| [Building an LLM-Powered Chatbot with Streamlit and Hugging Face](https://youtu.be/uvSEmGUqGEk?si=5lA5Bq3whmStAxvV) [![streamlitchatbot](images/Intel-AI-Essentials_4.png)](https://youtu.be/uvSEmGUqGEk?si=5lA5Bq3whmStAxvV) | Build your own chatbot on Hugging Face with Streamlit. I will show you how to connect your OpenAI API compatible endpoint and model to a Hugging Face Space app that you can use for your own chat applications. The model inference endpoints are hosted on Intel Gaudi or Intel Xeon and deployed on Denvr Dataworks' cloud servers. | 630 |
| [Build an LLM-Powered Chatbot with Streamlit and Hugging Face](https://www.intel.com/content/www/us/en/developer/videos/llm-chatbot-with-streamlit-and-hugging-face.html#gs.nmhwrx) [![llmchatbot](https://github.com/user-attachments/assets/0ef85a2d-cc6f-4605-8681-d7e5b3838df4)](https://www.intel.com/content/www/us/en/developer/videos/llm-chatbot-with-streamlit-and-hugging-face.html#gs.nmhtse)| Construct a chatbot with a Streamlit* front end using the power of LLMs. Connect your OpenAI*-compatible API and model endpoint to Hugging Face*. In this demonstration, the model inference endpoints are hosted on Intel® Gaudi® accelerators and deployed on Denvr Dataworks* cloud servers. | - |
| [Drug Discovery and Building Your Own LLM Chatbot with LobeChat](https://youtu.be/iDTTD3h5rFo?si=-i9tmPEZy7KC8C0-) [![chatbot](images/Intel-AI-Essentials_3.png)](https://youtu.be/iDTTD3h5rFo?si=-i9tmPEZy7KC8C0-) | Come and build your very own LLM chatbot with LobeChat—no code required. Use the LobeChat web UI with an OpenAI API compatible endpoint.  Experiment with prompts to build a drug discovery app. The model inference endpoints are hosted on Intel Gaudi accelerators and Intel Xeon CPUs, deployed on Denvr Dataworks' cloud servers. | 330,246 |
| [Generate Code for a Stock Trading Application with DeepSeek, Part 1/4](https://youtu.be/p7Sv4l_v2Mk?si=ZKBDTUdS5Qq1CTFC) [![stockpart1](images/Intel-AI-Essentials_1-A.png)](https://youtu.be/p7Sv4l_v2Mk?si=ZKBDTUdS5Qq1CTFC)| Come and learn how to generate code using DeepSeek to build a stock trading application. I showcase a Streamlit application on Hugging Face, where I have the options to run with popular models including DeepSeek, Llama, Mistral, and Falcon. It is easy to build on Intel with an OpenAI-compatible API key. The model inference endpoints are hosted on Intel Gaudi or Intel Xeon and deployed on Denvr Dataworks' cloud servers.| 401,967 |
| [Generate Code for a Stock Trading Application with DeepSeek, Part 2/4](https://youtu.be/qpR_znaPjPs?si=XO-wa5WxtKFGBn3k) [![stockpart1](images/Intel-AI-Essentials_1-B.png)](https://youtu.be/qpR_znaPjPs?si=XO-wa5WxtKFGBn3k)| Come and learn how to generate code using DeepSeek to build a stock trading application. I showcase a Streamlit application on Hugging Face, where I have the options to run with popular models including DeepSeek, Llama, Mistral, and Falcon. It is easy to build on Intel with an OpenAI-compatible API key. The model inference endpoints are hosted on Intel Gaudi or Intel Xeon and deployed on Denvr Dataworks' cloud servers.| 344 |
| [Generate Code for a Stock Trading Application with DeepSeek, Part 3/4](https://youtu.be/FjwmvjkwhdA?si=ZHAIKajHyfh7KYe_) [![stockpart1](images/Intel-AI-Essentials_1-C.png)](https://youtu.be/FjwmvjkwhdA?si=ZHAIKajHyfh7KYe_)| Come and learn how to generate code using DeepSeek to build a stock trading application. I showcase a Streamlit application on Hugging Face, where I have the options to run with popular models including DeepSeek, Llama, Mistral, and Falcon. It is easy to build on Intel with an OpenAI-compatible API key. The model inference endpoints are hosted on Intel Gaudi or Intel Xeon and deployed on Denvr Dataworks' cloud servers.| 626 |
| [Generate Code for a Stock Trading Application with DeepSeek, Part 4/4](https://youtu.be/Z_Di7gz6TUU?si=LO1MD9AQkahtspkH) [![stockpart1](images/Intel-AI-Essentials_1-D.png)](https://youtu.be/Z_Di7gz6TUU?si=LO1MD9AQkahtspkH)| Come and learn how to generate code using DeepSeek to build a stock trading application. I showcase a Streamlit application on Hugging Face, where I have the options to run with popular models including DeepSeek, Llama, Mistral, and Falcon. It is easy to build on Intel with an OpenAI-compatible API key. The model inference endpoints are hosted on Intel Gaudi or Intel Xeon and deployed on Denvr Dataworks' cloud servers.| 456 |
| [Generating Code for a Stock Trading Application with DeepSeek*](https://www.intel.com/content/www/us/en/developer/videos/code-for-stock-trading-application-with-deepseek.html#gs.mgd8nk) [![stocktrading](https://github.com/user-attachments/assets/dc0a0786-db5f-47a2-954d-f644c0581948)](https://www.intel.com/content/www/us/en/developer/videos/code-for-stock-trading-application-with-deepseek.html#gs.mgd8nk) | Learn how to leverage DeepSeek* to generate an initial stock trading application. Model inference endpoints are hosted on Intel® Gaudi® AI Accelerators and deployed on Denvr Dataworks cloud servers. The deployment is simplified with an OpenAI-compatible API key.| - |
| [Planning Your Next Vacation with VacAIgent and CrewAI](https://youtu.be/kMgbShdQqgE?si=nd_1tlkOMqrYfDqC) [![vacaigent](images/Intel-AI-Essentials_2.png)](https://youtu.be/kMgbShdQqgE?si=nd_1tlkOMqrYfDqC) | Plan your next vacation with AI agents. Get the costs and fetch all the relevant information from the web with modern agentic AI and LLMs. The model inference endpoints are hosted on Intel Gaudi or Intel Xeon and deployed on Denver Dataworks' cloud servers. | 341,367 |
| [CNCF On demand webinar: Building Cloud Native Agentic Workflows in Healthcare with AutoGen](https://youtu.be/F38MNP9O2Rs?si=A31j7N9iPrJfh17M) [![agentsautogen](https://github.com/user-attachments/assets/bc9becb7-0524-44be-828c-8f21068eb3b9)](https://youtu.be/F38MNP9O2Rs?si=A31j7N9iPrJfh17M) | This session explores the integration of AI agents into preventative healthcare with AutoGen, an open-source agentic AI framework. The solution employs a multi-agent system connected to open-source LLMs such as Llama-3.3-70B-Instruct and DeepSeek-R1-Distill-Llama-70B. | 423 |
| [How DeepSeek Applies Reasoning to Math Problems](https://youtube.com/shorts/bucScZ9dfvk?si=4garmaUVUuIXKrX0) [![deepseekmath](https://github.com/user-attachments/assets/132805de-63d8-4604-9ac3-89f16e305ce6)](https://youtube.com/shorts/bucScZ9dfvk?si=4garmaUVUuIXKrX0) | A quick comparison of two AI models: deepseek-ai/DeepSeek-R1-Distill-Llama-8B model and meta-llama/Meta-Llama-3.1-70B-Instruct. The models are running on Intel® Gaudi® AI accelerators, hosted by Denvr Dataworks. [@Intel comment on X](https://x.com/intel/status/1887594179351531927) | 1,983 |
| [How Well Does DeepSeek Reason? I Put It to the Test on My AI PC](https://www.youtube.com/shorts/cROVQuz1rWQ) [![deepseekollama](https://github.com/user-attachments/assets/2dc9bd02-e437-459f-8fcc-3744569fe71a)](https://www.youtube.com/shorts/cROVQuz1rWQ) | Running two AI Small Language Models (SLMs) models on my local AI PC with Intel Core Ultra using the Ollama framework: deepseek-ai/DeepSeek-R1-Distill-Llama-8B model and meta-llama/Llama-3.1-8B. [@Intel comment on X](https://x.com/intel/status/1887605902208897193) | 2,406 |
| [Seismic Data to Subsurface Models with OpenFWI: Training an AI Model with PyTorch](https://www.youtube.com/watch?v=zvk3Rr-OjU0) [![Seismic Data to Subsurface Models with OpenFWI: Training an AI Model with PyTorch](https://github.com/bconsolvo/bconsolvo/assets/15691316/4a67d2be-0470-4324-ac8c-b89e3217088a)](https://www.youtube.com/watch?v=zvk3Rr-OjU0) | Obtaining an accurate “picture” of the subsurface is not as simple as snapping a picture on a smartphone. Seismic exploration is a key component in creating images of the subsurface and finding essential minerals in the subsurface. Building images of the subsurface is akin to ultrasound technology used to image the human body. Learn how to train a neural network with PyTorch on a CPU, going directly from seismic data to a subsurface model. | 1,361 |
| [How to Set Up Cloud-Based Distributed Training to Fine-Tune an LLM](https://www.intel.com/content/www/us/en/developer/videos/cloud-based-distributed-training-fine-tune-an-llm.html#gs.9sldf8) [![How to Set Up Cloud-Based Distributed Training to Fine-Tune an LLM](https://github.com/bconsolvo/bconsolvo/assets/15691316/2df2c978-17a6-4727-8e31-d1d65cb5db54)](https://www.intel.com/content/www/us/en/developer/videos/cloud-based-distributed-training-fine-tune-an-llm.html#gs.9sldf8) | Learn how to fine-tune [nanoGPT](https://huggingface.co/gpt2) (124M parameter) model on a cluster of CPUs on Google Cloud Platform. The model is trained on the [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) dataset in a distributed setting, using 4th Gen. Intel® Xeon® Scalable CPUs. The project builds upon the initial codebase of [nanoGPT](https://github.com/karpathy/nanoGPT), by Andrej Karpathy. The objective is to understand how to set up distributed training so that you can fine-tune to your specific objective. The end result of training here will result in a base LLM that can generate words, or tokens, but it will only be suitable for your use-case when you fine-tune it on your specific task and dataset. | - |
| [XGBoost* Kubeflow* Pipeline: Intel® Cloud Optimization Modules for Microsoft](https://www.youtube.com/watch?v=TB3noZr8lZM) [![XGBoost* Kubeflow* Pipeline Intel® Cloud Optimization Modules for Microsoft Intel Software](https://github.com/bconsolvo/bconsolvo/assets/15691316/5029988e-62d8-445d-8317-e299b1a9fc96)](https://www.youtube.com/watch?v=TB3noZr8lZM) | Learn how to build secure, scalable, and accelerated XGBoost pipelines on an Azure Kubernetes service cluster, leveraging Intel SGX. This tutorial walks you through the process from setting up the container to building the full Kubeflow Pipeline using an example application. Access the full source code on [GitHub](https://bit.ly/495trID). | 446 |
| [CPU accelerated fine-tuning for image segmentation using PyTorch](https://www.youtube.com/watch?v=LVZWm5GFvAw) [![CPU accelerated fine-tuning for image segmentation using PyTorch](https://github.com/bconsolvo/bconsolvo/assets/15691316/0b64b923-bff0-4442-b0b7-88497863394d)](https://www.youtube.com/watch?v=LVZWm5GFvAw) | Fine-tuning neural networks has historically been quite slow and cumbersome on CPUs. However, with mixed precision BF16 training, the Intel Extension for PyTorch has made fine-tuning training feasible on a CPU and perhaps even preferred where cost and availability are key factors. In this tutorial, I will walk you through a real-world example of training an AI image segmentation model using PyTorch 1.13.1 (with ResNet34 architecture); the model will learn to identify roads and speed limits only from satellite images. | 796 |
| [Physics and Deep Learning for First Breaks](https://youtu.be/g8GkR6NLeqU) [![Physics Deep Learning First Breaks](https://github.com/bconsolvo/bconsolvo/assets/15691316/b0eda12b-0980-4821-b1d1-30048f7bebd2)](https://youtu.be/g8GkR6NLeqU) | 	Microseismic monitoring is a crucial element to understanding hydraulic fracturing operations prior to oil and gas production. One of the more tedious quality control (QC) measures that must often be performed following a microseismic processing workflow is a visual inspection of seismic data to determine whether the data contain microseismic events or only noise. We propose using a supervised deep learning algorithm, a convolutional neural network (CNN), to automatically classify microseismic events from noise. Using our deep learning approach, we show that the time for QC can be reduced from weeks to hours with high accuracy. | 101 |
| [Underground Salt Domes! Fun With Deep Learning](https://www.youtube.com/watch?v=Mj4LVjSZYmc) [![EAGE2020 Salt Body Detection](https://github.com/bconsolvo/bconsolvo/assets/15691316/079ec0e1-ebed-40a5-8997-f46b55b9f988)](https://www.youtube.com/watch?v=Mj4LVjSZYmc) | Interpreting salt bodies in the subsurface is a challenging manual task that can take weeks to complete. Obtaining accurate picks of salt is very important, because errors in the placement of salt can result in severe degradation of the seismic image. The U-Net architecture proved robust with the placement of salt at 98% accuracy. Beyond accuracy, U-Net also proved to be the fastest, requiring only 3.5 hours to predict salt on the 3D seismic volume. The results presented here along with other recent studies of deep learning for salt interpretation represent a clear shift in the seismic interpretation workflow. | 97 |
| [Find the Humor in Text Data: NLP with Intel & Habana*](https://www.intel.com/content/www/us/en/developer/videos/finding-the-humor-in-text-data-nlp-intel-habana.html?) [![Find the Humor in Text Data: NLP with Intel & Habana*](https://github.com/bconsolvo/bconsolvo/assets/15691316/e9661f04-f5f0-4884-976b-6c3d40167e7a)](https://www.intel.com/content/www/us/en/developer/videos/finding-the-humor-in-text-data-nlp-intel-habana.html?) | Learn how to train a binary classification natural language processing (NLP) model on a humor dataset, where each statement is labeled as humorous or not humorous. The training is performed on a powerful Intel Gaudi GPU. Also learn how to quantize a model to speed up inference by 1.8x, taking it from FP32 format to INT8 format without significant accuracy loss. | - |

*******
<!--- 
### <p align="center"><a href="https://medium.com/@benjamin.consolvo"  target="Medium"> <img src="https://upload.wikimedia.org/wikipedia/commons/0/0d/Medium_%28website%29_logo.svg"  height="20"/></a></p>
--->
## Articles
Here are some of my published articles, covering topics like fine-tuning LLMs, automatic speech recognition (ASR), stable diffusion, quantization, computer vision, and PyTorch.

| Title | Publication |Date | 
| ----- | ----- | ----- | 
| [Upscale Everything: Super-Resolution Across AMD Hardware](https://www.amd.com/en/developer/resources/technical-articles/2026/upscale-everything-super-resolution-across-amd-hardware-.html) | AMD Technical Articles & Blogs | June 11, 2026 | 
| [Powering Agentic AI with CPUs: LangChain, MCP, and vLLM on Google Cloud](https://community.intel.com/t5/Blogs/Tech-Innovation/Artificial-Intelligence-AI/Powering-Agentic-AI-with-CPUs-LangChain-MCP-and-vLLM-on-Google/post/1718907) | Intel Community Blogs | Sep. 24, 2025 |
| [Deploying AI Agents Locally with Qwen3, Qwen-Agent, and Ollama](https://medium.com/intel-tech/deploying-ai-agents-locally-with-qwen3-qwen-agent-and-ollama-cad452f20be5) | Medium - Intel Tech | May 28, 2025 | 
| [Deploying AI Agents Locally with Qwen3, Qwen-Agent, and Ollama](https://dev.to/bconsolvo/deploying-ai-agents-locally-with-qwen3-qwen-agent-and-ollama-1ddm)| Dev.To - Self-Published | May 28, 2025 | 
| [How Well Does DeepSeek Reason? I Put It to the Test on My AI PC](https://medium.com/@benjamin.consolvo/how-well-does-deepseek-reason-90a647fa6d56) | Medium - Self-Published |  Feb. 5, 2025 | 
| [Applying DeepSeek Reasoning to Math Problems](https://medium.com/@benjamin.consolvo/applying-deepseek-reasoning-to-math-problems-f0f4b14fbf5c) | Medium - Self-Published |  Feb. 5, 2025 | 
| [Deploying Kubeflow on Intel Xeon CPUs on Google Cloud Platform](https://medium.com/@benjamin.consolvo/deploying-kubeflow-on-intel-xeon-cpus-on-google-cloud-platform-b6c3186661f7) | Medium - Self-Published |  Feb. 5, 2025 | 
| [Setting Up Cloud-Based Distributed Training to Fine-Tune LLMs: Fine-Tuning the nanoGPT Model for Language Tasks](https://medium.com/intel-analytics-software/how-to-set-up-cloud-based-distributed-training-to-fine-tune-an-llm-a232f1fd21db) | Medium - Intel Analytics Software |  Mar. 29, 2024 | 
| [Automatic Speech Recognition Using OpenAI Whisper without a GPU: Easy Step-by-Step Guide to English and French Transcription and Translation on CPUs](https://medium.com/intel-analytics-software/automatic-speech-recognition-using-openai-whisper-without-a-gpu-9d316a93860a) |  Medium - Intel Analytics Software |  Mar. 13, 2024 | 
| [GenAI Essentials: Inference with Falcon-7B and Zephyr-7B on the Intel Developer Cloud](https://medium.com/intel-analytics-software/genai-essentials-ce60412832d1) | Medium - Intel Analytics Software | Dec. 4, 2023 | 
| [GenAI Essentials (Part 1): Large Language Models with Camel 5B and Open LLaMa 3B v2](https://medium.com/intel-analytics-software/genai-playground-llms-with-camel-5b-and-open-llama-3b-v2-on-the-latest-intel-gpu-868f84486f88) | Medium - Intel Analytics Software | Oct. 15, 2023 | 
| [GenAI Essentials (Part 2): Text-to-Image Stable Diffusion with Stability AI and CompVis on the Latest Intel GPU](https://medium.com/intel-analytics-software/genai-playground-text-to-image-stable-diffusion-with-stability-ais-v2-1-sdxl-1-0-ddae835aa356) | Medium - Intel Analytics Software | Oct. 15, 2023 | 
| [GenAI Essentials (Part 3): Image-to-Image Stable Diffusion With Runway ML’s v1–5 and Stability AI’s v2–1 on the Latest Intel GPU](https://medium.com/better-programming/genai-playground-image-to-image-stable-diffusion-with-runway-mls-v1-5-and-stability-ai-s-v2-1-on-a6342ec0d591) | Medium - Better Programming | Oct. 15, 2023 | 
| [Seismic Data to Subsurface Models with OpenFWI: Training an AI Model on the Latest Intel Xeon CPU with PyTorch 2.0](https://medium.com/better-programming/seismic-data-to-subsurface-models-with-openfwi-bcca0218b4e8) | Medium - Better Programming | Jun. 30, 2023 | 
| [Accelerated Image Segmentation Using PyTorch: Using Intel Extension for PyTorch to Boost Image Processing Performance](https://medium.com/intel-analytics-software/accelerated-image-segmentation-using-pytorch-9aaba6c36737) | Medium - Intel Analytics Software | Mar. 22, 2023 |
| [Dynamic-TinyBERT: Experiments on SQuAD1.1 Q&A Data](https://medium.com/@benjamin.consolvo/dynamic-tinybert-3aeae5de5dca) | Medium - Self-Published | Mar. 20, 2023 | 
| [Quantizing a DistilBERT Humor NLP Model: Going from FP32 to INT8 for Faster Inference with Optimum Intel and Intel Neural Compressor](https://medium.com/intel-analytics-software/quantizing-a-distilbert-humor-nlp-model-c638058bb7d) | Medium - Intel Analytics Software | Dec. 12, 2022 | 
| [Training an NLP Humor Model Using Habana Gaudi HPUs: Exploratory Data Analysis, Text Tokenization, and Model Training](https://medium.com/p/496a75e57680) | Medium - Intel Analytics Software | Dec. 9, 2022 |
| [Accelerating Credit Card Fraud Detection: Improving Machine Learning Performance with Intel-Optimized Software](https://medium.com/intel-analytics-software/accelerating-credit-card-fraud-detection-f136fe56b1ac) | Medium - Intel Analytics Software | Dec. 5, 2022 |

*******
## Conference Talks
Samples of my speaking engagements at technical conferences.
| Title and Link | Conference | Location | 
| ----------- | ----------- | ----------- |
| [Building Cloud Native Agentic Workflows on Kubernetes for Preventative Healthcare](https://kccncna2025.sched.com/event/27Fcx/building-cloud-native-agentic-workflows-on-kubernetes-for-preventative-healthcare-benjamin-consolvo-amd-daron-yondem-aws) | [2025 KubeCon + CloudNativeCon North America](https://events.linuxfoundation.org/kubecon-cloudnativecon-north-america/) | Atlanta, GA |
| [Automatic Speech Recognition Using OpenAI Whisper Without a GPU](https://pytorchconference.sched.com/event/28nTH/poster-presentations-applied-ai)| [2025 PyTorch Conference](https://events.linuxfoundation.org/pytorch-conference/) | San Francisco, CA |
| [3D land full-waveform inversion in the Permian Basin: A case study at Quail Ridge East](https://doi.org/10.1190/image2024-4099383.1) | [2024 Fourth International Meeting for Applied Geoscience & Energy](https://www.imageevent.org/) | Houston, TX | 
| [Seismic Data to Subsurface Models with OpenFWI](https://www.youtube.com/watch?v=iuFQx6Gu3A4) | [2024 Energy HPC Conference](https://events.rice.edu/event/347481-17th-annual-energy-hpc-conference) - AI in Energy Workshop | Houston, TX |
| [Intel Cloud Optimization Modules](https://www.oneapi.io/event-sessions/intel-cloud-optimization-modules-ai-2023/) | [2023 oneAPI DevSummit for AI](https://www.oneapi.io/events/oneapi-devsummit-for-ai-2023/) | Virtual | 
| [Seismic Data to Subsurface Models with OpenFWI](https://www.youtube.com/watch?v=TPp_Zyco6X4) | [2023 PyTorch Conference](https://pytorch.org/blog/pytorch-conference-2023/) | San Francisco, CA |
| [Find the Humor in Text Data: NLP with Intel & Habana*](https://www.intel.com/content/www/us/en/developer/videos/finding-the-humor-in-text-data-nlp-intel-habana.html) | [2022 Intel Innovation](https://www.intel.com/content/www/us/en/newsroom/resources/2022-intel-innovation.html#gs.9j06j5) | San Jose, CA |
| [Combining physics and deep learning to automatically pick first breaks in the Permian Basin](https://doi.org/10.1190/segam2021-3579730.1) | [2021 First International Meeting for Applied Geoscience & Energy](https://library.seg.org/doi/10.1190/segeab.40) | Houston, TX | 
| [Deep learning for salt body detection: A practical approach](https://eage.eventsair.com/machine-learning-houston-2020/speakers) | [2020 EAGE Machine Learning Houston](https://eage.eventsair.com/machine-learning-houston-2020/) | Houston, TX | 
| [Deep learning for salt body detection: A practical approach](https://doi.org/10.3997/2214-4609.202010270) | [2020 EAGE 82nd Annual International Conference and Exhibition](https://eage.eventsair.com/annual-conference-online/) | Virtual | 
| [Microseismic event or noise: Automatic classification with convolutional neural networks](https://doi.org/10.1190/segam2020-3414896.1) | 2020 SEG 90th Annual International Meeting | Houston, TX | 
| [Deep learning for salt body detection applied to 3D Gulf of Mexico data](https://doi.org/10.1190/segam2020-3417484.1) | 2020 SEG 90th Annual International Meeting | Houston, TX | 
| [FWI with Scaled-Sobolev Preconditioning Applied to Short-offset Vibroseis Field Data](https://doi.org/10.3997/2214-4609.201701164) | [2017 EAGE 79th Annual International Conference and Exhibition](https://www.earthdoc.org/content/proceedings/paris2017-annual) | Paris, France | 

*******

<!---
### <p align="center">Publications <br><br><a href="https://scholar.google.com/citations?hl=en&user=1GJmQsYAAAAJ&view_op=list_works&sortby=pubdate"  target="Google Scholar"> <img src="https://upload.wikimedia.org/wikipedia/commons/2/28/Google_Scholar_logo.png"  height="20"/></a></p> 
--->
## Formal Publications
A list of my formal research publications.

| PDF      | Citation |
| ----------- | ----------- |
| [🏜 [PDF]](https://github.com/user-attachments/files/18578480/consolvo-2024-3d-land-full-waveform-inversion-in-the-permian-basin-a-case-study-at-quail-ridge-east.pdf) | <b>Consolvo, B.</b>, 2024, 3D land full-waveform inversion in the Permian Basin: A case study at Quail Ridge East: Fourth International Meeting for Applied Geoscience & Energy, Society of Exploration Geophysicists and American Association of Petroleum Geologists. doi: https://doi.org/10.1190/image2024-4099383.1. |
| [🏜 [PDF]](https://www.nature.com/articles/s41598-024-68573-7.pdf) | Jin, P., Y. Feng, S. Feng, H. Wang, Y. Chen, <b>B. Consolvo</b>, Z. Liu, Y. Lin, 2024, An Empirical Study of Large-Scale Data-Driven Full Waveform Inversion, Scientific Reports 14, 20034. doi: https://doi.org/10.1038/s41598-024-68573-7. |
| [🌄[PDF]](https://github.com/bconsolvo/bconsolvo/files/8657308/Consolvo2021_DeepLearningFirstBreaks.pdf) | <b>Consolvo, B. P.</b>, B. DeMoss, M. Duiker, 2021, Combining physics and deep learning to automatically pick first breaks in the Permian Basin: First International Meeting for Applied Geoscience & Energy, Society of Exploration Geophysicists. doi: https://doi.org/10.1190/segam2021-3579730.1. |
| [🧂[PDF]](https://github.com/bconsolvo/bconsolvo/files/8657307/Consolvo2020_EAGE_SaltML2.pdf)  | Zabihi Naeini, E., <b>B. P. Consolvo</b>, P. Docherty, and J. Uwaifo, 2020, Deep learning for salt body detection: A practical approach: 82nd Annual International Conference and Exhibition, EAGE, Extended Abstracts. doi: https://doi.org/10.3997/2214-4609.202010270. |
| [🧂[PDF]](https://github.com/bconsolvo/bconsolvo/files/8657249/Consolvo2020_SaltML.pdf) | <b>Consolvo, B. P.</b>, E. Zabihi Naeini, and P. Docherty, 2020, Deep learning for salt body detection applied to 3D Gulf of Mexico data: 90th Annual International Meeting, SEG, Expanded Abstracts. doi: https://doi.org/10.1190/segam2020-3417484.1. |
| [〰️[PDF]](https://github.com/bconsolvo/bconsolvo/files/8657301/Consolvo2020_MicroseismicML.pdf) | <b>Consolvo, B. P.</b>, and M. Thornton, 2020, Microseismic event or noise: Automatic classification with convolutional neural networks: 90th Annual International Meeting, SEG, Expanded Abstracts. doi: https://doi.org/10.1190/segam2020-3414896.1. |
| [🌎[PDF](https://hdl.handle.net/20.500.14721/27935) | <b>Consolvo, B. P.</b>, 2018, Full-Waveform Inversion with Scaled-Sobolev Preconditioning Applied to Vibroseis Field Data: Western University Electronic Thesis and Dissertation Repository. doi: https://hdl.handle.net/20.500.14721/27935. |
| [🌎[PDF]](https://github.com/bconsolvo/bconsolvo/files/8657305/Consolvo2017_FWIOhio.pdf)  | <b>Consolvo, B. P.</b>, M. A. H. Zuberi, R. G. Pratt, and P. W. Cary, 2017, FWI with Scaled-Sobolev Preconditioning Applied to Short-offset Vibroseis Field Data: 79th Annual International Conference and Exhibition, EAGE, Extended Abstracts. doi: https://doi.org/10.3997/2214-4609.201701164. |

*******
<!--- 
### <p align="center"><a href="https://huggingface.co/bconsolvo" target=""> <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" height="20"/></a></p>
--->
## Hugging Face Contributions

Some of the model cards, articles, and spaces I have contributed to Hugging Face.

| Title | Contribution Type |
| ----- | ----- | 
| [Ryzen AI 1.8.0 SD Models](https://huggingface.co/collections/amd/ryzen-ai-180-sd-models) | Collection (Creator & Maintainer) | 
| [Stable Diffusion 1.5 on AMD AI PC NPU](https://huggingface.co/amd/stable-diffusion-1.5-amdnpu) | Model Card | 
| [SD-Turbo on AMD NPU](https://huggingface.co/amd/sd-turbo-amdnpu) | Model Card | 
| [SDXL-Turbo on AMD NPU](https://huggingface.co/amd/sdxl-turbo-amdnpu) | Model Card | 
| [SDXL-Base on AMD NPU](https://huggingface.co/amd/sdxl-base-amdnpu) | Model card | 
| [Segmind-Vega on AMD NPU](https://huggingface.co/amd/segmind-vega-amdnpu) | Model Card | 
| [Stable Diffusion 3 Medium on AMD NPU](https://huggingface.co/amd/stable-diffusion-3-medium-amdnpu) | Model Card | 
| [Stable Diffusion 3.5 Medium on AMD NPU](https://huggingface.co/amd/stable-diffusion-3.5-medium-amdnpu) | Model Card | 
| [SESR-M7 on AMD AI PC NPU](https://huggingface.co/amd/sesr-m7-256x256-tiles-amdnpu) | Model Card | 
| [Real-ESRGAN 128x128 for 4x Single Image Super-Resolution on AMD AI PC NPU](https://huggingface.co/amd/realesrgan-128x128-tiles-amdnpu) | Model Card | 
| [Real-ESRGAN 256x256 for 4x Single Image Super-Resolution on AMD AI PC NPU](https://huggingface.co/amd/realesrgan-256x256-tiles-amdnpu) | Model Card | 
| [Real-ESRGAN 512x512 for 4x Single Image Super-Resolution on AMD AI PC NPU](https://huggingface.co/amd/realesrgan-512x512-tiles-amdnpu) | Model Card | 
| [Real-ESRGAN 1024x1024 for 4x Single Image Super-Resolution on AMD AI PC NPU](https://huggingface.co/amd/realesrgan-1024x1024-tiles-amdnpu) | Model Card | 
| [Intel AI for Enterprise Inference - LLM Chatbot](https://huggingface.co/spaces/Intel/intel-ai-enterprise-inference) | Space | 
| [Stock Trader](https://huggingface.co/spaces/Intel/stocktrader) | Space |
| [VacAIgent](https://huggingface.co/spaces/Intel/vacaigent) | Space | 
| [Preventative Healthcare](https://huggingface.co/spaces/Intel/preventative_healthcare) | Space | 
| [Fine-Tune Meta Llama 3.2-Vision-Instruct Multimodal LLM on Intel Accelerators](https://huggingface.co/blog/bconsolvo/llama3-vision-instruct-fine-tuning) | Community Article |
| [Llava-Gemma-7b](https://huggingface.co/Intel/llava-gemma-7b) | Model Card |
| [Llava-Gemma-2b](https://huggingface.co/Intel/llava-gemma-2b) | Model Card | 
| [Running Large Multimodal Models on an AI PC's NPU](https://huggingface.co/blog/bconsolvo/llava-gemma-2b-aipc-npu) | Community Article | 
| [DPT-Large](https://huggingface.co/Intel/dpt-large) | Model Card | 
| [DPT-Hybrid](https://huggingface.co/Intel/dpt-hybrid-midas) | Model Card | 
| [Neural-Chat-7b-v3-3-Slerp](https://huggingface.co/Intel/neural-chat-7b-v3-3-Slerp) | Model Card |
| [Neural-Chat-7b-v3-1](https://huggingface.co/Intel/neural-chat-7b-v3-1) | Model Card | 
| [Neural-Chat-7b-v3](https://huggingface.co/Intel/neural-chat-7b-v3) | Model Card | 
| [Neural-Chat-7b-v3-2](https://huggingface.co/Intel/neural-chat-7b-v3-2) | Model Card |
| [Neural-Chat-7b-v1-1](https://huggingface.co/Intel/neural-chat-7b-v1-1) | Model Card |
| [90% Sparse BERT-Base (uncased) Prune Once For All](https://huggingface.co/Intel/bert-base-uncased-sparse-90-unstructured-pruneofa) | Model Card |
| [90% Sparse DistilBERT-Base (uncased) Prune Once for All](https://huggingface.co/Intel/distilbert-base-uncased-sparse-90-unstructured-pruneofa) | Model Card |
| [90% Sparse BERT-Large (uncased) Prune Once for All](https://huggingface.co/Intel/bert-large-uncased-sparse-90-unstructured-pruneofa) | Model Card |
| [85% Sparse DistilBERT-Base (uncased) Prune Once for All](https://huggingface.co/Intel/distilbert-base-uncased-sparse-85-unstructured-pruneofa) | Model Card | 
| [85% Sparse BERT-Base (uncased) Prune Once For All](https://huggingface.co/Intel/bert-base-uncased-sparse-85-unstructured-pruneofa) | Model Card | 
| [80% 1x4 Block Sparse BERT-Base (uncased) Fine Tuned on SQuADv1.1](https://huggingface.co/Intel/bert-base-uncased-squadv1.1-sparse-80-1x4-block-pruneofa) | Model Card | 
| [Question & Answer with Sparse BERT using the SQuAD dataset](https://huggingface.co/spaces/Intel/qa_sparse_bert) | Space | 
| [Dynamic-TinyBERT](https://huggingface.co/Intel/dynamic_tinybert) | Model Card | 
| [INT8 DistilBERT base uncased finetuned SST-2](https://huggingface.co/Intel/distilbert-base-uncased-finetuned-sst-2-english-int8-static) | Model Card |

*******
<!--- 
### <p align="center"><a href="https://www.kaggle.com/bconsolvo" target="Kaggle"> <img src="https://www.kaggle.com/static/images/site-logo.svg" height="20"/></a></p>
--->
## Kaggle Contributions 
Here are a few of my Python notebooks I have published on Kaggle, including one detailing the hardware available on the platform. 

| Title | 
| ----- | 
| [Training humor detection with DistilBERT](https://www.kaggle.com/code/bconsolvo/training-humor-detection-with-distilbert) |
| [Hardware Available on Kaggle](https://www.kaggle.com/code/bconsolvo/hardware-available-on-kaggle) |
| [U-Net Convolutional Neural Network - Salt or Not](https://www.kaggle.com/code/bconsolvo/u-net-convolutional-neural-network-salt-or-not) | 

*******
## GitHub Activity
<!---
### <p align="center"><a href="https://www.github.com/bconsolvo" target="GitHub"> <img src="https://upload.wikimedia.org/wikipedia/commons/2/29/GitHub_logo_2013.svg" height="20"/></a></p>
--->

A sample of my direct contributions to GitHub.

| Activity Title & Link | Contribution Type | Description |
| ----- | ----- | ----- | 
| [AMD Playbooks](https://github.com/amd/playbooks) | Repo (Lead Engineer) | Official repository of AMD Playbooks: open-source, step-by-step guides for running generative AI workloads on AMD hardware. As lead engineer I drive the playbook content, CI validation, and the automated + human translation overlays across 30 locales. See my [pull requests](https://github.com/amd/playbooks/pulls?q=author%3Abconsolvo) and [issues](https://github.com/amd/playbooks/issues?q=author%3Abconsolvo). | 
| [SD-Sandbox](https://github.com/amd/sd-sandbox) | Repo (Contributor) | Open-source Stable Diffusion examples and workflows for AMD Ryzen AI software. | 
| [LIRA](https://github.com/amd/LIRA) | Repo (Contributor) | A tool to easily deploy automatic speech recognition (ASR) models on the NPUs of AMD Ryzen AI 300 series laptops. | 
| [OpenAI's Whisper for Automatic Speech Recognition on Intel](https://github.com/intel/ai-innovation-bridge/blob/master/workshops/whisper/consolvo_whisper_workshop.ipynb) | Repo | In this Jupyter Notebook, I show how to use OpenAI's powerful Whisper model for translation and transcription of English and French on an Intel CPU. | 
| [Intel® Optimized Cloud Modules for GCP: nanoGPT Distributed Training](https://github.com/intel/intel-cloud-optimizations-gcp/tree/main/distributed-training/nlp) | Repo | A guided tour on fine-tuning nanoGPT (124M parameter) model on a cluster of CPUs on Google Cloud Platform. | 
| [CPU Accelerated Fine-Tuning for Image Segmentation using PyTorch](https://github.com/intel/intel-extension-for-pytorch/blob/master/examples/cpu/usecase_spacenet5/20230303_consolvo_spacenet5_ipex.ipynb) | Python Notebook | Comprehensive tutorial on a deep learning (pixel segmentation) task on the official Intel Extension for PyTorch repository. An accompanying blog was posted on the [official PyTorch website here](https://pytorch.org/blog/accelerated-image-seg/). | 
| [Remove metadata.clusterName entirely from cluster.yaml](https://github.com/GoogleCloudPlatform/kubeflow-distribution/pull/426) | Pull Request | In deploying Kubeflow on GCP, I noticed problems with the cluster.yaml file and contributed to the formal GCP implementation | 
| [Natural Language Processing: Detecting Humor with DistilBERT on Habana Gaudi](https://github.com/intel/ai-innovation-bridge/tree/master/hackathons/hack-for-good-2022/natural-language-processing-track) | Repo | Led an AI hackathon for a NLP task of detecting humor, using deep learning and Habana Gaudi HPU accelerators.  |

*******
<!---
### <p align="center">Podcasts</p>
--->
## Podcasts
| Podcast | Episode Title | Apple | Google | Spotify | Published Date | 
| ----- | ----- | ----- | ----- | ----- | ----- |
| Practical AI | Gaudi processors & Intel's AI portfolio | [Apple](https://podcasts.apple.com/us/podcast/gaudi-processors-intels-ai-portfolio/id1406537385?i=1000664599062) | - | [Spotify](https://open.spotify.com/episode/1QwhhhK484sXhgkyN4RuZr) | Aug. 7, 2024 |
| Code Together | How Copilot, ChatGPT, Stable Diffusion and Generative AI Will Change How We Develop, Work and Live | [Apple](https://podcasts.apple.com/us/podcast/how-copilot-chatgpt-stable-diffusion-and-generative/id1510537499?i=1000589490841) | [Google](https://podcasts.google.com/feed/aHR0cHM6Ly9jb25uZWN0ZWRzb2NpYWxtZWRpYS5jb20vY2hhbm5lbC9jb2RlLXRvZ2V0aGVyLw?sa=X&ved=0CAUQ9sEGahgKEwjI9cL1uuX5AhUAAAAAHQAAAAAQ7A) | [Spotify](https://open.spotify.com/episode/5gL4MohKAi5hiKwxu1yf1q?si=LeWktZCfRVeOdWLlfdREqw&nd=1) | Dec. 8, 2022 |


*******

## Work Experience
My journey in work has mostly been focused around AI, cybersecurity, geophysics. For more detail, please visit my [LinkedIn profile](https://linkedin.com/in/bconsolvo).

| Company | Role | Location | Dates | 
| ----- | ----- | ----- | ----- |
| AMD | SMTS AI Engineer | Rathdrum, ID | 09/2025 - Present | 
| Intel | Senior Staff AI Engineer; AI Engineering Manager | Conroe, TX | 04/2022 - 09/2025 | 
| Zvelo | Senior AI Software Engineer (Computer Vision) | Spring, TX | 06/2020 - 04/2022 | 
| Fairfield Geotechnologies | Research Data Scientist and Geophysicist (FWI) | Houston, TX | 05/2019 - 05/2020 | 
| MicroSeismic | Python Developer; Geophysicist; Field Geophysicist | Houston, TX | 02/2018 - 04/2019 | 
| ExxonMobil | Geophysics Intern (FWI Research) | Spring, TX | 01/2017 - 06/2017 | 

*******
## Education
Starting from a strong foundation of mathematics, I moved into teaching and then a [thesis-based](https://hdl.handle.net/20.500.14721/27935) geophysics degree.

| School | Degree | Location | Dates |
| ----- | ----- | ----- | ----- |
| University of Western Ontario | Master of Science in Geophysics | London, Ontario | 09/2015 - 01/2018 | 
| Crandall University | Bachelor of Education in K-12 Teaching | Moncton, New Brunswick | 09/2010 - 05/2012 | 
| Queen's University | Bachelor of Science in Mathematics | Kingston, Ontario | 09/2006 - 05/2010 | 


*******
## Contact

If you would like to connect with me to collaborate or to ask me questions, feel free to reach out to me over [LinkedIn](https://linkedin.com/in/bconsolvo).




<!---
<a href="https://www.uwo.ca/" target="blank">
<img align="center" src="https://user-images.githubusercontent.com/15691316/167665214-4a7063b3-ba02-4622-a5eb-c9c98db8bf8b.svg" alt="Western" height="30" width="30" />
Western University </a> - Master of Science in Geophysics. <br/>
--->
<!---

<a href="https://www.intel.com/" target="blank">
<img align="center" src="https://user-images.githubusercontent.com/15691316/167534242-f101eebe-03f8-4f0b-897b-f9ccf407cf8b.png" alt="Intel" height="30" width="30" />
Intel </a> - I am currently leading the new AI Developer Program team to drive broad developer education and adoption programs within the software developer community. You can learn more about my career from my LinkedIn profile: https://www.linkedin.com/in/bconsolvo. <br/> 
<br/>
I have spent a significant amount of my career focused on the applications of deep learning and computer vision to business tasks. I have included some of these below:

| Task      | CV Methods | DL Frameworks | Architectures
| ----------- | ----------- | ----------- | ----------- |
| 🐟 Phishing Website Detection      | Image Classification, Object Detection | [PyTorch](https://pytorch.org/), [TensorFlow](https://www.tensorflow.org), [Detectron2](https://github.com/facebookresearch/detectron2) | Faster R-CNN, ResNet50, ResNet101 |
| 🧂 Subsurface Salt Detection   | Pixel Segmentation | [TensorFlow](https://www.tensorflow.org) | U-Net |
| 〰️ Microseismic Event Detection   | Binary Image Classification | [TensorFlow](https://www.tensorflow.org) | CNNs |
| 🌄 First Break Picking   | Image Semantic Segmentation, Image Reconstruction | [DeepLabv3](https://github.com/VainF/DeepLabV3Plus-Pytorch), [PyTorch](https://pytorch.org/) | ResNet, DeepLabv3 |
--->





<!--
**bconsolvo/bconsolvo** is a ✨ _special_ ✨ repository because its `README.md` (this file) appears on your GitHub profile.

Here are some ideas to get you started:

- 🔭 I’m currently working on ...
- 🌱 I’m currently learning ...
- 👯 I’m looking to collaborate on ...
- 🤔 I’m looking for help with ...
- 💬 Ask me about ...
- 📫 How to reach me: ...

- ⚡ Fun fact: ...
-->
