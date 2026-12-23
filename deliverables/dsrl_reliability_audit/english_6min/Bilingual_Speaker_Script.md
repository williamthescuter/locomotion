# DSRL-NA 个人展示：逐句中英对照练习稿

**预计时长：5–6 分钟｜英文正文约 750 词**

练习方法：先读中文，确认自己理解；再朗读英文。正式展示时只看英文，不需要读中文。下表中的大写音节表示重读，例如 **ri-LIE-uh-BIL-uh-tee**。

---

## Slide 1 — Title｜标题页｜0:00–0:30

**Good evening.**  
大家晚上好。

**Today I will present my individual work on DSRL-NA.**  
今天我将介绍我在 DSRL-NA 上完成的个人工作。

**My question is simple: if we keep training one part of the system, will the complete policy become more reliable?**  
我的研究问题很简单：如果我们继续训练系统中的某一个部分，完整策略会变得更可靠吗？

**I studied this question in MuJoCo Walker2D with three independent training seeds.**  
我在 MuJoCo Walker2D 环境中，用三个独立的训练种子研究了这个问题。

**The main result is that critic-only updates gave inconsistent changes, while two hundred thousand actor-only updates reduced return in all three seeds.**  
主要结果是：只更新 critic 带来了不一致的变化，而二十万次只更新 actor 的训练在三个种子中都降低了回报。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| individual | /ˌɪndɪˈvɪdʒuəl/ | in-di-**VI**-ju-al | 个人的 |
| policy | /ˈpɑːləsi/ | **PO**-luh-see | 策略 |
| reliable | /rɪˈlaɪəbəl/ | ri-**LIE**-uh-bul | 可靠的 |
| independent | /ˌɪndɪˈpendənt/ | in-di-**PEN**-dent | 独立的 |
| inconsistent | /ˌɪnkənˈsɪstənt/ | in-kun-**SIS**-tent | 不一致的 |
| return | /rɪˈtɜːrn/ | ri-**TURN** | 回报，不是“返回” |

---

## Slide 2 — System and Question｜系统与问题｜0:30–1:15

**First, here is the system.**  
首先，我来介绍这个系统。

**DSRL-NA keeps the diffusion generator fixed.**  
DSRL-NA 保持扩散生成器不变。

**It trains a noise actor to steer the generator, an action critic to score real actions, and a noise critic to guide actor learning.**  
它训练 noise actor 来引导生成器，训练 action critic 为真实动作打分，并训练 noise critic 来指导 actor 的学习。

**At deployment, K equals one means that we sample and execute one action chunk.**  
在部署时，K 等于 1 表示我们采样并执行一个动作块。

**I also added K equals four as a test-time intervention.**  
我还加入了 K 等于 4，作为测试阶段的一种干预。

**It selects the best of four chunks using twin action critics.**  
它使用两个 action critic，从四个动作块中选出得分最高的一个。

**This selection step is my addition, not a standard step from the original paper.**  
这个选择步骤是我加入的，不是原论文中的标准步骤。

**My question is whether optimizing one module reliably improves the deployed policy.**  
我的问题是：优化一个模块，能否可靠地改善实际部署的策略？

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| diffusion | /dɪˈfjuːʒən/ | di-**FYOO**-zhun | 扩散 |
| generator | /ˈdʒenəreɪtər/ | **JE**-nuh-ray-ter | 生成器 |
| steer | /stɪr/ | steer，读起来像“斯提尔” | 引导、操控 |
| deployment | /dɪˈplɔɪmənt/ | di-**PLOY**-ment | 部署 |
| execute | /ˈeksɪkjuːt/ | **EK**-si-kyoot | 执行 |
| intervention | /ˌɪntərˈvenʃən/ | in-ter-**VEN**-shun | 干预 |
| module | /ˈmɑːdʒuːl/ | **MO**-jool | 模块 |

---

## Slide 3 — Controlled Interventions｜受控干预｜1:15–1:55

**I used two controlled interventions, starting from the same source checkpoints.**  
我采用了两种受控干预，二者都从相同的原始检查点开始。

**For the critic-only arm, I collected twenty thousand new transitions and applied fifty thousand action-critic updates.**  
在只训练 critic 的实验组中，我收集了两万条新的状态转移，并进行了五万次 action critic 更新。

**The actor and the other modules were frozen.**  
actor 和其他模块都被冻结，不参与训练。

**For the actor-only arm, I applied zero, fifty thousand, or two hundred thousand noise-actor updates.**  
在只训练 actor 的实验组中，我分别进行了零次、五万次或二十万次 noise actor 更新。

**Both critics and the replay data were fixed, with no new environment interaction.**  
两个 critic 和回放缓冲数据都保持不变，也没有新的环境交互。

**I used seeds two, three, and four, one hundred paired evaluation episodes per method, and final checkpoints only.**  
我使用第 2、3、4 号种子；每种方法进行 100 个配对评估回合；并且只评估最终检查点。

**This design separates the effect of each intervention.**  
这种设计可以把每种干预的影响单独区分出来。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| controlled | /kənˈtroʊld/ | kun-**TROHLD** | 受控的 |
| checkpoint | /ˈtʃekpɔɪnt/ | **CHEK**-point | 检查点、保存的模型 |
| transition | /trænˈzɪʃən/ | tran-**ZI**-shun | 状态转移 |
| frozen | /ˈfroʊzən/ | **FROH**-zen | 冻结的、不训练的 |
| replay | /ˈriːpleɪ/ | **REE**-play | 回放，这里指回放缓冲数据 |
| evaluation | /ɪˌvæljuˈeɪʃən/ | i-val-yoo-**AY**-shun | 评估 |
| episode | /ˈepɪsoʊd/ | **E**-pi-sohd | 一个评估回合 |

---

## Slide 4 — Critic-Only Result｜只训练 Critic 的结果｜1:55–2:40

**Here is the critic-only result.**  
这里是只训练 critic 的结果。

**The comparison is the return change from source K four to critic-only K four within each seed.**  
这里的比较是：在每个种子内部，从原始模型的 K4 到只训练 critic 后的 K4，回报发生了多少变化。

**Seed two improved by seventy-eight point zero eight.**  
第 2 号种子提高了 78.08。

**Seed three decreased by nineteen point four six.**  
第 3 号种子下降了 19.46。

**Seed four improved by thirty-four point eight one.**  
第 4 号种子提高了 34.81。

**The mean change was positive thirty-one point one five, but the descriptive ninety-five percent interval ranged from negative ninety point two six to positive one hundred fifty-two point five five.**  
平均变化为 +31.15，但描述性的 95% 区间从 −90.26 延伸到 +152.55。

**So the average was positive, but the direction was not consistent across seeds.**  
因此，平均值虽然为正，但不同种子的变化方向并不一致。

**This experiment does not confirm a stable improvement from additional critic training.**  
因此，这个实验不能确认额外的 critic 训练能够带来稳定的提升。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| comparison | /kəmˈpærɪsən/ | kum-**PA**-ri-sun | 比较 |
| decrease | /dɪˈkriːs/ | di-**KREES** | 下降；此处作动词 |
| mean | /miːn/ | mean | 平均值 |
| descriptive | /dɪˈskrɪptɪv/ | di-**SKRIP**-tiv | 描述性的 |
| interval | /ˈɪntərvəl/ | **IN**-ter-vul | 区间 |
| consistent | /kənˈsɪstənt/ | kun-**SIS**-tent | 一致的 |
| stable | /ˈsteɪbəl/ | **STAY**-bul | 稳定的 |

---

## Slide 5 — Actor-Only Result｜只训练 Actor 的结果｜2:40–3:30

**The actor-only result was more consistent.**  
只训练 actor 的结果更加一致。

**After two hundred thousand updates, K one return decreased in every seed.**  
经过二十万次更新后，K1 的回报在每一个种子中都下降了。

**The changes were negative one hundred forty-seven point three three, negative seventy-seven point nine six, and negative one hundred twenty-six point three five.**  
三个变化值分别为 −147.33、−77.96 和 −126.35。

**The mean decrease was one hundred seventeen point two one, and the descriptive interval stayed below zero.**  
平均下降值为 117.21，而且描述性区间整体低于零。

**Early termination also increased by ten, seven, and sixteen percentage points, although its cross-seed interval still crossed zero.**  
提前结束率也分别上升了 10、7 和 16 个百分点，不过它的跨种子区间仍然跨过零。

**Therefore, the main supported result is the return decrease, not a guaranteed increase in falls.**  
因此，有实验依据支持的主要结果是回报下降，而不是“摔倒一定会增加”。

**More actor optimization did not improve deployment under these fixed-critic and fixed-replay conditions.**  
在固定 critic 和固定回放数据的条件下，更多的 actor 优化并没有改善部署表现。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| termination | /ˌtɜːrmɪˈneɪʃən/ | ter-mi-**NAY**-shun | 终止 |
| percentage | /pərˈsentɪdʒ/ | per-**SEN**-tij | 百分比 |
| although | /ɔːlˈðoʊ/ | all-**THOH** | 虽然、尽管 |
| supported | /səˈpɔːrtɪd/ | suh-**POR**-tid | 有依据支持的 |
| guaranteed | /ˌɡærənˈtiːd/ | ga-run-**TEED** | 有保证的 |
| optimization | /ˌɑːptɪməˈzeɪʃən/ | op-ti-muh-**ZAY**-shun | 优化 |
| condition | /kənˈdɪʃən/ | kun-**DI**-shun | 条件 |

---

## Slide 6 — Qualitative Failure Case｜定性失败案例｜3:30–4:05

**This paired example shows what the numerical change can look like.**  
这个配对案例展示了数值变化在实际运行中可能是什么样子。

**It uses training seed two and the same environment and policy seeds for both models.**  
它使用第 2 号训练种子，并且两个模型使用相同的环境种子和策略种子。

**The source policy completed one thousand raw steps and achieved a return of three thousand eight hundred forty-five.**  
原始策略完成了 1000 个原始步数，取得了 3845 的回报。

**After two hundred thousand actor-only updates, the policy terminated after three hundred ninety-six steps with a return of one thousand three hundred fifty-seven.**  
经过二十万次只训练 actor 的更新后，策略在第 396 步终止，回报为 1357。

**This is only one illustrative case.**  
这只是一个用于说明问题的案例。

**It was selected after the main metrics were fixed, and it was not used to calculate the quantitative results.**  
它是在主要指标确定之后才选出的，并且没有被用来计算定量结果。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| numerical | /nuːˈmerɪkəl/ | noo-**ME**-ri-kul | 数值的 |
| achieve | /əˈtʃiːv/ | uh-**CHEEV** | 达到、取得 |
| terminate | /ˈtɜːrmɪneɪt/ | **TER**-mi-nate | 终止 |
| illustrative | /ɪˈlʌstrətɪv/ | i-**LUS**-truh-tiv | 说明性的 |
| metric | /ˈmetrɪk/ | **ME**-trik | 指标 |
| quantitative | /ˈkwɑːntəteɪtɪv/ | **KWON**-tuh-tay-tiv | 定量的 |

---

## Slide 7 — Follow-Up Diagnostic｜后续诊断｜4:05–4:50

**I completed the follow-up diagnostic without further training.**  
我已经完成了后续诊断，没有进行额外训练。

**It covered nine existing models and four thousand six hundred eight candidate rollouts.**  
它覆盖了九个现有模型和 4608 条候选轨迹。

**The mean Spearman correlation was negative zero point zero three five for the source, positive zero point zero six five at fifty thousand updates, and positive zero point one six seven at two hundred thousand updates.**  
Spearman 相关系数的平均值在原始模型、五万次更新和二十万次更新时分别为 −0.035、+0.065 和 +0.167。

**Therefore, critic ranking did not show a simple decline with actor dose.**  
因此，critic 的排序质量没有呈现随 actor 训练剂量增加而简单下降的趋势。

**The paired action RMS drift was zero point one eight eight seven at fifty thousand and zero point one eight eight nine at two hundred thousand.**  
配对动作的 RMS 漂移在五万次和二十万次更新时分别为 0.1887 和 0.1889。

**Drift appeared by fifty thousand updates and barely changed at two hundred thousand.**  
漂移在五万次更新时已经出现，到二十万次更新时几乎没有进一步变化。

**These results do not support a simple explanation that progressively worse critic ranking caused the return loss.**  
这些结果不支持“critic 排序逐渐变差导致了回报下降”这一简单解释。

**But they do not identify the actual mechanism.**  
但它们也没有确定真正的机制。

**This is an initial-state audit, not exact full-trajectory calibration.**  
这是一项初始状态审计，而不是对完整轨迹的精确价值校准。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| diagnostic | /ˌdaɪəɡˈnɑːstɪk/ | die-ug-**NOS**-tik | 诊断 |
| Spearman | /ˈspɪrmən/ | **SPEER**-mun | 斯皮尔曼排序相关 |
| correlation | /ˌkɔːrəˈleɪʃən/ | kor-uh-**LAY**-shun | 相关性 |
| dose | /doʊs/ | dohs | 剂量，这里指训练更新次数 |
| decline | /dɪˈklaɪn/ | di-**KLINE** | 下降 |
| drift | /drɪft/ | drift | 漂移 |
| mechanism | /ˈmekənɪzəm/ | **MEK**-uh-niz-um | 机制 |
| calibration | /ˌkælɪˈbreɪʃən/ | ka-li-**BRAY**-shun | 校准 |

---

## Slide 8 — Conclusions and Limits｜结论与局限｜4:50–5:35

**To conclude, additional critic-only training did not confirm a stable K four gain under my protocol.**  
总而言之，在我的实验方案下，额外的 critic-only 训练没有确认稳定的 K4 收益。

**Actor-only training with two hundred thousand updates reduced K one return in all three seeds.**  
二十万次 actor-only 训练在三个种子中都降低了 K1 回报。

**My contribution is a reproducible audit that connects module optimization with value ranking and deployed behavior.**  
我的贡献是一套可复现的审计，它把模块优化、价值排序和部署行为联系起来。

**The scope is limited to shortened Walker2D training and these specific interventions.**  
研究范围仅限于缩短的 Walker2D 训练和这些特定的干预。

**The results do not show that full joint DSRL training fails, and they do not directly describe real robots or other tasks.**  
这些结果并不能说明完整的联合 DSRL 训练会失败，也不能直接描述真实机器人或其他任务。

**The next steps are to add more seeds, matched joint-dose controls, trajectory-level value audits, and more tasks.**  
下一步是增加更多种子、匹配的联合训练剂量对照、轨迹层面的价值审计，以及更多任务。

**Thank you.**  
谢谢大家。

**I welcome your questions.**  
欢迎大家提问。

### 本页难词

| 单词 | 音标 | 重音与拼读提示 | 中文 |
|---|---|---|---|
| additional | /əˈdɪʃənəl/ | uh-**DI**-shuh-nul | 额外的 |
| protocol | /ˈproʊtəkɔːl/ | **PROH**-tuh-kol | 实验方案、规程 |
| contribution | /ˌkɑːntrɪˈbjuːʃən/ | kon-tri-**BYOO**-shun | 贡献 |
| reproducible | /ˌriːprəˈduːsəbəl/ | ree-pruh-**DOO**-suh-bul | 可复现的 |
| audit | /ˈɔːdɪt/ | **AW**-dit | 审计、系统检查 |
| scope | /skoʊp/ | skohp | 范围 |
| specific | /spəˈsɪfɪk/ | spuh-**SI**-fik | 特定的 |
| joint | /dʒɔɪnt/ | joynt | 联合的 |

---

## 数字与术语的读法提醒

- **200k**：读 **two hundred thousand**，不要读成“two hundred K”。
- **K1 / K4**：分别读 **K one / K four**。
- **78.08**：读 **seventy-eight point zero eight**，小数点后的数字逐个读。
- **−117.21**：读 **negative one hundred seventeen point two one**。
- **seed**：本展示中指“随机种子”，不是植物种子的含义。
- **critic**：价值评分模块；**actor**：产生或引导动作的策略模块。
- **source**：指干预前的原始模型，不要读成“资源”的意思。
- **early termination**：提前结束；它不完全等同于摔倒，因此讲结果时不要直接说成 fall。
- **return**：累计回报，数值越高通常表示任务表现越好。
