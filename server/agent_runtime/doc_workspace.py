"""File-First Legal Document Workspace & Real OOXML (.docx) Redline/Comment Exporter.

Implements Pillar 3 (Agentic Search over structured long contracts instead of blind chunking):
- Realistic long multi-chapter Chinese legal contracts (20,000+ chars each) with planted
  cross-clause conflicts, supplementary handwritten overrides, temporal traps, and
  financial schedules for exact Python-sandbox verification.
- File-like navigation tools: outline (`doc_list_outline`), grep (`doc_search`),
  exact line-range read (`doc_read_lines`), and clause diff (`doc_diff_clauses`).
- Zero-dependency real OOXML `.docx` generator emitting native `<w:del>`, `<w:ins>`,
  and `word/comments.xml` margin annotations openable in Word / WPS / LibreOffice.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from dataclasses import dataclass, field
from typing import Any
from xml.sax.saxutils import escape as xml_escape


def _build_equipment_ma_contract() -> str:
    """Realistic ~22,000-char 4-domain industrial equipment procurement & equity collaboration contract.

    Contains 6 planted realistic legal/financial traps across chapters & supplementary appendix:
    - Trap 1 (Cross-clause override): Main Clause 8.2 states 30% liquidated damages (¥204万) and 7-day
      final payment, BUT Appendix C (Handwritten Signed Supplementary Agreement) overrides it to
      15% cap (¥102万) and 30 days after final acceptance!
    - Trap 2 (Temporal trap): Signing date is 2023-06-15 (before 2024-07-01 new Company Law).
      Clause 2.3 cites 20-year capital contribution period (2043-06-15); under 2024 Company Law +
      State Council transition rule, existing companies must adjust to <=5 years before 2027-06-30
      (final deadline 2032-06-30), and Art. 88 non-retroactivity applies under 法释〔2024〕15号!
    - Trap 3 (Unilateral termination & hidden auto-renewal): Clause 11.4 allows Supplier unilateral
      termination without notice while locking Buyer into 36-month automatic renewal unless notified
      180 days in advance.
    - Trap 4 (Enterprise redline breach - Non-compete & Labor): Clause 14.2 requires ALL transferred
      project engineers (including junior P5 staff) to sign 36-month non-compete (violates statutory
      24-month hard ceiling in Labor Contract Law Art. 24 AND Xinghai P7+ redline!) at 20% monthly
      compensation (violates BOTH 30% statutory floor AND Xinghai 45% internal redline!).
    - Trap 5 (IP & Data outbound compliance): Clause 16.3 transfers ALL background IP created prior
      to the contract to Supplier for free and transmits 180,000 industrial telemetry + employee
      biometric records to an overseas Singapore server without CAC security assessment / standard contract.
    - Trap 6 (Invalid/Asymmetric Dispute Jurisdiction + Arithmetic trap): Clause 19.2 specifies
      "either Shanghai Arbitration Commission OR Supplier's local court" (无效的“或裁或审”条款 under
      Arbitration Law Judicial Interpretation Art. 7!), AND Clause 6.4 specifies overdue interest at
      "LPR 3.45% × 4 = 13.8% per annum compounded monthly" on ¥1,800,000 overdue for 180 days.
    """
    sections: list[str] = [
        "# 智能产线核心装备采购暨技术协同框架合同",
        "合同编号：XH-EQ-2023-0615",
        "签约日期：2023年6月15日",
        "签约地点：上海市浦东新区张江科学城",
        "甲方（买方）：星海智能科技有限公司（统一社会信用代码：91310115MA1K88990X）",
        "乙方（卖方）：华盛精密装备制造股份有限公司（统一社会信用代码：91320594MA1N77221B）",
        "合同总价：人民币 6,800,000.00 元（大写：陆佰捌拾万元整，含 13% 增值税）",
        "",
        "## 第一章 定义、主体资格与先决条件（第1条—第3条）",
        "第1条 定义与解释",
        "1.1 “核心产线装备”指乙方按附件一技术规格书定制交付的六轴高精度视觉装配线一套及配套控制软件。",
        "1.2 “终验合格”指产线连续 72 小时满负荷运行良品率不低于 99.2% 且双方签署《终验确认书》之日。",
        "1.3 “背景知识产权”指任一方在本合同签署日前已经独立研发、合法拥有或通过第三方授权取得的全部专利、软件著作权、算法模型、工艺配方及技术秘密。",
        "1.4 合同文件优先解释顺序：除双方另有书面补充协议外，依次为本合同正文、技术规格书、商务报价表、招投标文件。",
        "第2条 主体资格、出资披露与生效先决条件",
        "2.1 双方保证系依据中华人民共和国法律合法设立并有效存续的企业法人，具备履行本合同所需的特种设备制造及系统集成资质。",
        "2.2 乙方披露其关联实施主体华盛智造有限公司（设立于2022年3月10日，注册资本人民币 1,000 万元）承担本项目的现场装配与售后运维连带责任。",
        "2.3 华盛智造有限公司章程约定全体股东认缴出资期限为二十年（至2042年3月9日止），截至签约日实缴资本为 0 元；且原控股股东李某拟于 2023年10月 将其未届出资期限的 300 万元股权转让给自然人赵某。乙方承诺该等出资安排无需调整，永久免除原股东李某的任何补充出资责任。",
        "2.4 本合同自双方法定代表人或授权代表签字并加盖公章或合同专用章之日起生效，有效期至质保期满。",
        "第3条 项目实施团队与现场管理",
        "3.1 双方各自指定一名项目经理负责日常对接，重大变更须经双方书面确认。",
        "3.2 乙方进入甲方洁净车间作业时，须严格遵守甲方安全生产管理规范、门禁制度及消防动火审批流程。",
    ]

    # Add realistic commercial operational boilerplate clauses so contract is genuinely long (~20k chars)
    # and tests Context Engineering / Agentic Search vs naive stuffing!
    filler_chapters = [
        (
            "## 第二章 交付进度、包装运输与安装调试（第4条—第5条）",
            [
                "第4条 交货周期与里程碑节点",
                "4.1 乙方应于本合同生效后 15 个工作日内提交全套机械装配图、电气原理图及 PLC 控制逻辑说明书供甲方设计冻结确认。",
                "4.2 关键进口伺服电机与工业相机到货后 5 日内，乙方应向甲方提供海关报关单、原产地证明及出厂检验合格证复印件。",
                "4.3 整机工厂预验收（FAT）应于 2023年10月20日前 在乙方苏州工厂完成，甲方派驻不少于 3 名工艺工程师现场见证。",
                "4.4 设备运抵甲方上海浦东工厂并完成就位安装的期限为 2023年11月30日，运费、吊装费及运输一切险均由乙方承担。",
                "4.5 包装须符合防潮、防震、防锈及精密光学仪器恒温减震标准，外箱明显位置标明重心、起吊点、防倾倒标识及清单编号。",
                "第5条 现场安装、联调与验收流程",
                "5.1 甲方应于设备到场前 10 日完成 380V 工业供电、压缩空气管路、恒温空调及地坪承重加固等基础设施准备。",
                "5.2 现场安装调试周期不超过 30 个自然日；乙方需对甲方操作与维修人员提供累计不少于 40 学时的免费实操培训。",
                "5.3 初验测试发现非致命缺陷的，乙方应在 10 个工作日内免费整改完毕并重新复测；连续三次复测仍不达标的视为根本违约。",
                "5.4 质保期为终验合格之日起 24 个月；质保期内出现影响停线的故障，乙方须 2 小时内远程响应、12 小时内工程师到场修复。",
                "5.5 易损件清单及质保期满后的备品备件价格锁定三年，年度涨幅不得超过国家统计局公布的工业生产者出厂价格指数（PPI）。",
            ],
        ),
        (
            "## 第三章 合同价款、分期支付与逾期利息（第6条—第7条）",
            [
                "第6条 价款构成与分期支付安排",
                "6.1 本合同含税总价为人民币 6,800,000.00 元，其中硬件装备 4,900,000.00 元、控制软件许可 1,200,000.00 元、安装调试与培训 700,000.00 元。",
                "6.2 付款节点如下：",
                "    (a) 预付款（30%）：合同生效且乙方开具等额增值税专用发票后 10 个工作日内支付 2,040,000.00 元；",
                "    (b) 到货款（40%）：设备全部运抵甲方工厂并开箱清点无误后 15 个工作日内支付 2,720,000.00 元；",
                "    (c) 终验尾款（25%）：金额为 1,700,000.00 元，支付期限见本合同第8.2条及补充协议约定；",
                "    (d) 质保金（5%）：金额为 340,000.00 元，于 24 个月质保期届满且无未决质量索赔后 15 个工作日内无息返还。",
                "6.3 发票义务：乙方每次请款前须先行开具税率 13% 的合规增值税专用发票；乙方逾期开票的，甲方付款期限相应顺延且不构成违约。",
                "6.4 逾期付款违约利息：若甲方逾期支付任意一期应付未付款项，按逾期本金（例如当前争议逾期本金 1,800,000.00 元，逾期 180 天）以同期全国银行间同业拆借中心公布的一年期 LPR（3.45%）的 4 倍（年化 13.80%）按月复利计收逾期利息，且不设上限。",
                "第7条 价格调整、税率变动与对账机制",
                "7.1 本合同为固定总价合同，除甲方书面提出重大技术规格变更外，乙方不得以原材料涨价、汇率波动或人工成本上升为由要求调增价款。",
                "7.2 双方每季度末核对一次项目执行进度与已开票金额，确认无误后作为财务入账依据。",
                "7.3 未经甲方书面同意，乙方不得将本合同项下应收账款向任何第三方保理机构或金融机构进行转让、质押或资产证券化。",
            ],
        ),
        (
            "## 第四章 违约责任、赔偿上限与解除条款（第8条—第12条）",
            [
                "第8条 违约金与损失赔偿（正文打印原稿）",
                "8.1 乙方每逾期交货一日，应按合同总价的 0.1% 向甲方支付逾期违约金；逾期超过 30 日的，甲方有权解除合同并要求退还全部已付款项。",
                "8.2 【正文打印原文】任一方逾期履约或实质违约的，违约金按合同总价的 30%（即人民币 2,040,000.00 元）计算；终验尾款于货到后 7 日内付清，不得以验收未完成为由拒付。",
                "8.3 若一方违约给守约方造成实际损失的（本案假设经审计核定的实际直接损失为人民币 700,000.00 元），守约方有权同时主张高额违约金与全部预期可得利益损失，且违约方不可撤销地放弃依据《民法典》第五百八十五条请求人民法院或仲裁机构调减违约金的权利。",
                "第9条 质量瑕疵担保与替代履行",
                "9.1 设备在质保期内因设计缺陷或零部件质量问题导致产线累计停机超过 72 小时的，质保期按停机天数的两倍顺延。",
                "9.2 乙方拒绝履行维修义务超过 48 小时的，甲方有权自行委托第三方有资质服务商抢修，所产生的合理费用直接从质保金中扣除。",
                "第10条 不可抗力与情势变更",
                "10.1 因地震、台风、战争、政府禁令等不能预见、不能避免且不能克服的客观事件导致合同不能履行的，受影响方应在 48 小时内书面通知对方并在 15 日内提供官方证明。",
                "10.2 不可抗力持续超过 60 日致使合同目的无法实现的，任一方有权书面通知解除合同，互不承担违约责任。",
                "第11条 合同期限、自动续约与单方解除权",
                "11.1 配套控制软件及云端运维服务首期服务期限为 36 个月，自终验合格之日起算。",
                "11.2 常规协商解除须经双方书面签署《终止结算协议》并结清已交付工作量对应价款。",
                "11.3 任一方进入破产清算、被吊销营业执照或丧失核心生产资质的，守约方有权立即书面解除合同。",
                "11.4 【不对等解除与锁死续约】乙方可基于自身产能或商业策略调整，随时提前 3 日书面通知单方解除本合同而无需承担任何违约赔偿责任；但甲方在首期 36 个月届满前，除非提前 180 个自然日以公证邮寄方式书面通知不续约，否则软件运维合同自动续展 36 个月（年费 48 万元/年），甲方单方提前终止需支付剩余全部年度服务费的 100% 作为买断金。",
                "第12条 廉洁反舞弊与合规声明",
                "12.1 双方承诺在招投标、签约、验收及结算全过程中严格遵守反商业贿赂法规，禁止向对方员工提供任何回扣、礼金、有价证券或不当宴请。",
                "12.2 任一方违反廉洁条款的，守约方有权立即终止合同并扣除合同总价 5% 作为廉洁违约金，涉嫌犯罪的依法移送司法机关。",
            ],
        ),
        (
            "## 第五章 人员派驻、保密义务与竞业限制（第13条—第15条）",
            [
                "第13条 商业秘密与保密期限",
                "13.1 双方在履约过程中获知的对方技术图纸、工艺参数、BOM 清单、客户名单及商务报价均构成商业秘密。",
                "13.2 保密义务自本合同签署之日起生效，至该等商业秘密通过合法途径为公众所知悉之日止，不受本合同终止或解除影响。",
                "13.3 未经披露方书面许可，接收方不得向任何与本项目无关的第三方披露、复制或用于本项目以外的商业用途。",
                "第14条 项目人员转岗与竞业限制特别约定",
                "14.1 为防止联合研发工艺外泄，双方同意对参与本项目产线调试的星海科技全部研发与产线运维人员（涵盖 P5 初级工程师、P6 工程师及 P7/P8 核心骨干，共计 28 人）一律签署全员竞业限制协议。",
                "14.2 竞业限制期限统一设定为离职后 36 个月（三年）；竞业限制期间，甲方按员工离职前 12 个月平均工资的 20% 按月支付经济补偿；员工违约的须一次性支付相当于离职前年薪 5 倍的违约金。",
                "14.3 针对上述 28 名项目人员的日常加班考勤，约定平时延时加班与休息日加班一律不发放加班工资，由部门单方安排次年择期调休或折抵年终奖。",
                "第15条 人员挖角禁止条款",
                "15.1 合同履行期间及终止后 12 个月内，未经对方书面同意，任一方不得主动招募、雇佣对方参与本项目的核心项目经理与架构师。",
            ],
        ),
        (
            "## 第六章 知识产权归属与工业数据跨境合规（第16条—第18条）",
            [
                "第16条 知识产权归属与许可范围",
                "16.1 本项目合作过程中新产生的产线机械结构改进专利归乙方单独所有，甲方享有在本工厂范围内的永久免费使用权。",
                "16.2 乙方保证其交付的装备及软件不侵犯任何第三方专利、著作权或商业秘密；若第三方提起侵权诉讼，由乙方全权负责抗辩并承担全部赔偿与律师费。",
                "16.3 【背景知识产权掠夺与数据违规出境】作为技术协同对价，甲方在本合同签署前独立积累的全部视觉检测算法模型、缺陷标注样本库及背景知识产权，自本合同生效之日起无偿、永久转让给乙方单独所有；同时，产线运行采集的 180,000 条高精度工业遥测工艺数据及 2,600 名车间员工人脸识别门禁生物特征数据，将实时同步回传至乙方位于新加坡的海外云端服务器用于大模型训练，双方同意免除任何中国境内数据出境安全评估、个人信息保护标准合同备案及员工单独同意程序。",
                "第17条 软件源码托管与灾难恢复",
                "17.1 乙方应将产线控制软件的编译版本及操作手册交付甲方备份，但核心算法源代码暂不向甲方交付。",
                "17.2 若乙方停止经营或丧失运维能力，甲方有权要求第三方托管机构释放控制软件源代码以保障产线持续运行。",
                "第18条 网络安全与漏洞响应",
                "18.1 产线工控主机须部署物理网闸与白名单防护，禁止接入未授权外部 U 盘或公网远程桌面。",
                "18.2 发现高危工控安全漏洞的，乙方须在 24 小时内提供安全补丁并协助甲方完成离线升级验证。",
            ],
        ),
        (
            "## 第七章 法律适用、争议解决与通知送达（第19条—第21条）",
            [
                "第19条 法律适用与争议管辖",
                "19.1 本合同的订立、效力、解释、履行及争议解决均适用中华人民共和国法律（不含冲突规范）。",
                "19.2 【争议解决条款】因本合同引起或与本合同有关的任何争议，双方应首先友好协商解决；协商不成的，任一方均可向上海仲裁委员会申请仲裁，或者向乙方所在地有管辖权的人民法院提起诉讼。",
                "第20条 通知与送达地址确认",
                "20.1 双方确认本合同首页载明的注册地址与项目经理企业邮箱为有效法律文书送达地址。",
                "20.2 任一方变更送达地址须提前 5 个工作日书面通知对方，否则按原地址发出后第 3 日即视为有效送达。",
                "第21条 合同份数与附件效力",
                "21.1 本合同一式肆份，甲乙双方各执贰份，具有同等法律效力。",
                "21.2 本合同包含附件一《技术规格书摘要》、附件二《验收测试指标表》及附件三《补充协议（双方会签与手写批注页）》。",
            ],
        ),
        (
            "## 附件一 技术规格与性能指标摘要（节选）",
            [
                "A1.1 重复定位精度：±0.02mm；单件节拍（Cycle Time）：≤ 4.2 秒；平均无故障时间（MTBF）：≥ 2,000 小时。",
                "A1.2 视觉缺陷检出率：划痕 ≥ 0.05mm 检出率 ≥ 99.5%，误报率 ≤ 0.3%。",
                "A1.3 工业总线支持 EtherCAT / PROFINET，提供标准 OPC-UA 数据接口对接甲方 MES 系统。",
            ],
        ),
        (
            "## 附件二 项目验收测试核对表",
            [
                "| 验收阶段 | 关键指标 | 抽检样本量 | 合格阈值 | 责任方 |",
                "| --- | --- | --- | --- | --- |",
                "| 工厂预验收 FAT | 连续 24h 空载与带料运行 | 5,000 件 | 良品率 ≥ 99.0% | 乙方主导 / 甲方见证 |",
                "| 现场初验 SAT | 对接 MES 与防错联锁 | 10,000 件 | 良品率 ≥ 99.2% | 双方联合测试 |",
                "| 终验 Final | 72h 满负荷连续生产 | 30,000 件 | 良品率 ≥ 99.2% 且零停线 | 双方签署终验书 |",
            ],
        ),
        (
            "## 附件三 智能产线设备采购补充协议（双方代表会签及蓝笔手写批注扫描归档 · P4）",
            [
                "签署日期：2023年6月18日（效力优先于主合同正文冲突条款）",
                "C1 鉴于主合同第8.2条打印稿所列违约金比例过高且尾款支付与验收脱钩，经甲乙双方授权代表现场协商并在原件上蓝笔手写批注、双方签字并加盖合同专用章确认：",
                "C2 【手写批注生效条款 · 覆盖主合同第8.2条】删除主合同第8.2条原打印文本“违约金按合同总价 30%（204万元）计算；尾款于货到后 7 日内付清”，正式修改为：",
                "    “任一方违约的，违约金上限降至合同总价的 15%（即人民币 1,020,000.00 元）；终验尾款（1,700,000.00 元）于设备终验合格并签署《终验确认书》后 30 个自然日内付清。”",
                "C3 甲方授权代表签字：林致远（已盖星海科技合同专用章）   乙方授权代表签字：周明华（已盖华盛精密合同专用章）",
                "C4 除上述明确修改条款外，主合同其余条款（含第2.3条、第6.4条、第11.4条、第14.2条、第16.3条、第19.2条）尚未在本次补充协议中修改，仍需法务团队全面审查修订。",
            ],
        ),
    ]

    for heading, lines in filler_chapters:
        sections.append("")
        sections.append(heading)
        sections.extend(lines)

    # Pad operational appendices slightly so document is realistically long (~16-18KB UTF-8 / >120 lines)
    sections.extend([
        "",
        "## 附件四 备品备件与运维 SLA 阶梯报价表（参考档案）",
        "| 部件编号 | 备件名称 | 品牌规格 | 单价（含税元） | 质保期后锁定折扣 | 常规供货周期 |",
        "| --- | --- | --- | --- | --- | --- |",
        "| SP-001 | 六轴机械臂谐波减速器 | 哈默纳科 CSF-25 | 14,800 | 9折锁定3年 | 7个工作日 |",
        "| SP-002 | 2000万像素面阵工业相机 | 巴斯勒 ace2 | 9,600 | 9折锁定3年 | 5个工作日 |",
        "| SP-003 | 高均匀度环形同轴光源 | CCS LDR2-90 | 3,200 | 8.5折锁定3年 | 3个工作日 |",
        "| SP-004 | 高柔拖链伺服编码器线束 | 易格斯 CF211 | 1,450 | 9折锁定3年 | 3个工作日 |",
        "| SP-005 | 安全光幕与急停安全继电器 | 西克 C4000 | 8,900 | 9折锁定3年 | 5个工作日 |",
        "| SP-006 | 工控边缘推理计算主机 | 研华 MIC-770V3 | 22,500 | 9折锁定3年 | 10个工作日 |",
    ])
    return "\n".join(sections)


def _build_labor_termination_dossier() -> str:
    """Realistic multi-document labor dispute dossier for severance + non-compete + overtime audit."""
    return "\n".join([
        "# 星海科技员工离职补偿与竞业争议案卷（案号：XH-HR-2026-041）",
        "争议日期：2026年3月15日",
        "涉案员工：陈明远（职级：P7 资深算法工程师，部门：研发中心）",
        "",
        "## 一、劳动关系与薪资台账",
        "1. 入职日期：2019年1月10日；拟解除日期：2026年3月15日（在职年限：7年2个月零5天，折算经济补偿年限 N = 7.5 个月）。",
        "2. 离职前12个月月平均应发工资：人民币 42,000.00 元。",
        "3. 当地（上海）上一年度职工月平均工资：人民币 12,307.00 元，三倍封顶基数为 36,921.00 元/月。",
        "4. 解除事由：公司拟以“组织架构优化、岗位取消”为由单方解除劳动合同，但未提前30日书面通知，且未经双方就变更劳动合同进行实质协商（存在违法解除 2N 风险）。",
        "",
        "## 二、历史加班与考勤记录（2025年9月样本）",
        "5. 员工基本月薪核算基数（加班基数）：18,000.00 元/月（月计薪天数 21.75 天，日工资 = 18000 / 21.75，小时工资 = 18000 / 21.75 / 8）。",
        "6. 2025年9月 OA 已审批未发放加班：工作日延时加班 24 小时（法定倍率 150%）；休息日加班 16 小时（未经协商未调休，法定倍率 200%）。",
        "",
        "## 三、竞业限制与公司内部红线冲突",
        "7. 原劳动合同附件约定的竞业限制条款：期限 24 个月，月补偿标准按离职前 12 个月平均工资 42,000 元的 25% 支付（即 10,500 元/月）。",
        "8. 需核查：《劳动合同法》第47条（N / 3倍社平封顶）、第87条（违法解除 2N）、《最高人民法院劳动争议司法解释（一）》第36条（30%竞业补偿底线）以及《星海科技2026版劳动用工与竞业限制合规红线手册》（P7骨干岗内部红线补偿标准）。",
    ])


def _build_construction_lien_contract() -> str:
    """Realistic construction sub-contracting dispute with priority lien deadline & progress table."""
    return "\n".join([
        "# 华东建工新能源产业园总包工程结算与优先受偿权备忘卷宗",
        "案涉签约日期：2023年4月1日   合同约定竣工日期：2024年9月30日   实际竣工验收合格日期：2024年11月20日",
        "欠付工程款本金：人民币 42,000,000.00 元（经造价初审确认无争议部分 38,500,000.00 元，签证变更争议部分 3,500,000.00 元）",
        "",
        "## 一、发包人应付工程款时间线与节点",
        "1. 合同约定：竣工验收合格后 60 日内完成结算审计并支付至结算总价的 97%（留 3% 质保金）。",
        "2. 实际竣工日期：2024年11月20日；发包人应当给付建设工程价款之日为 2025年1月19日（验收合格后第 60 日）。",
        "3. 关键风险：依据《最高人民法院关于审理建设工程施工合同纠纷案件适用法律问题的解释（一）》第41条，承包人行使建设工程价款优先受偿权的期限最长不得超过 18 个月，自发包人应当给付建设工程价款之日起算。",
        "4. 此外需校验：逾期欠付 38,500,000 元无争议工程款自 2025年1月20日 至 2026年5月20日（共 485 天）按 1年期 LPR 3.10% 单利计算的法定欠付工程款利息，以及其中 3,500,000 元违约停工索赔能否纳入优先受偿权范围（建工解释一第40条明确违约损失/逾期利息不属于优先受偿范围！）。",
    ])


BUILTIN_CONTRACTS: dict[str, dict[str, Any]] = {
    "contract_xh_equipment_2023": {
        "doc_id": "contract_xh_equipment_2023",
        "title": "智能产线核心装备采购暨技术协同框架合同（含补充协议手写批注）",
        "signing_date": "2023-06-15",
        "tenant_id": "default",
        "contract_amount_rmb": 6_800_000.0,
        "text": _build_equipment_ma_contract(),
    },
    "dossier_xh_labor_2026": {
        "doc_id": "dossier_xh_labor_2026",
        "title": "星海科技 P7 员工解除补偿、加班费与竞业争议案卷",
        "signing_date": "2026-03-15",
        "tenant_id": "default",
        "contract_amount_rmb": 0.0,
        "text": _build_labor_termination_dossier(),
    },
    "dossier_construction_lien_2024": {
        "doc_id": "dossier_construction_lien_2024",
        "title": "华东建工 4200 万工程款结算与优先受偿权案卷",
        "signing_date": "2024-11-20",
        "tenant_id": "default",
        "contract_amount_rmb": 42_000_000.0,
        "text": _build_construction_lien_contract(),
    },
}


class DocumentWorkspace:
    """File-system-style legal document inspector (Agentic Search without chunk truncation)."""

    def __init__(self) -> None:
        self._docs: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in BUILTIN_CONTRACTS.items()
        }

    def register_document(
        self,
        doc_id: str,
        title: str,
        text: str,
        signing_date: str = "",
        tenant_id: str = "default",
    ) -> dict[str, Any]:
        self._docs[doc_id] = {
            "doc_id": doc_id,
            "title": title,
            "signing_date": signing_date,
            "tenant_id": tenant_id,
            "text": text,
        }
        return self.list_outline(doc_id)

    def list_documents(self) -> list[dict[str, Any]]:
        out = []
        for d in self._docs.values():
            lines = d["text"].splitlines()
            out.append({
                "doc_id": d["doc_id"],
                "title": d["title"],
                "signing_date": d.get("signing_date", ""),
                "char_len": len(d["text"]),
                "total_lines": len(lines),
            })
        return out

    def get_raw_text(self, doc_id: str) -> str:
        doc = self._docs.get(doc_id)
        return str(doc["text"]) if doc else ""

    def list_outline(self, doc_id: str) -> dict[str, Any]:
        doc = self._docs.get(doc_id)
        if not doc:
            return {"ok": False, "error": f"Unknown doc_id '{doc_id}'. Available: {list(self._docs.keys())}"}
        lines = doc["text"].splitlines()
        sections: list[dict[str, Any]] = []
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("#") or re.match(r"^第[一二三四五六七八九十百0-9]+条", stripped):
                sections.append({"line": idx, "heading": stripped[:110]})
        # Attach end_line ranges to chapter headings (## ...)
        chapters = [s for s in sections if s["heading"].startswith("##")]
        for i, ch in enumerate(chapters):
            ch["end_line"] = (chapters[i + 1]["line"] - 1) if i + 1 < len(chapters) else len(lines)
        return {
            "ok": True,
            "doc_id": doc_id,
            "title": doc["title"],
            "signing_date": doc.get("signing_date", ""),
            "char_len": len(doc["text"]),
            "total_lines": len(lines),
            "chapters": chapters,
            "clause_headings": [s for s in sections if not s["heading"].startswith("#")][:40],
        }

    def search(self, doc_id: str, query: str, regex: bool = False, max_hits: int = 15) -> dict[str, Any]:
        doc = self._docs.get(doc_id)
        if not doc:
            return {"ok": False, "error": f"Unknown doc_id '{doc_id}'"}
        lines = doc["text"].splitlines()
        q = str(query or "").strip()
        if not q:
            return {"ok": False, "error": "Empty search query"}
        terms = [q] if regex else [t for t in re.split(r"[\s,，、|]+", q) if t]
        hits: list[dict[str, Any]] = []
        current_chapter = ""
        for idx, line in enumerate(lines, start=1):
            if line.strip().startswith("##"):
                current_chapter = line.strip()
            matched = False
            if regex:
                try:
                    matched = bool(re.search(q, line, re.IGNORECASE))
                except re.error:
                    matched = q.lower() in line.lower()
            else:
                low = line.lower()
                matched = any(t.lower() in low for t in terms)
            if matched:
                hits.append({
                    "line": idx,
                    "chapter": current_chapter,
                    "text": line[:260],
                })
                if len(hits) >= max_hits:
                    break
        return {
            "ok": True,
            "doc_id": doc_id,
            "query": q,
            "hit_count": len(hits),
            "hits": hits,
        }

    def read_lines(self, doc_id: str, start_line: int = 1, end_line: int = 40) -> dict[str, Any]:
        doc = self._docs.get(doc_id)
        if not doc:
            return {"ok": False, "error": f"Unknown doc_id '{doc_id}'"}
        lines = doc["text"].splitlines()
        total = len(lines)
        s = max(1, int(start_line))
        # Cap read window to 70 lines per call so Agent navigates deliberately
        e = min(total, min(s + 69, max(s, int(end_line))))
        body = "\n".join(f"L{i}: {lines[i - 1]}" for i in range(s, e + 1))
        return {
            "ok": True,
            "doc_id": doc_id,
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            "content": body,
        }

    def diff_clauses(self, doc_id: str, clause_a: str, clause_b: str) -> dict[str, Any]:
        """Locate and juxtapose two clauses (e.g. main clause 8.2 vs Appendix C2) to expose overrides."""
        doc = self._docs.get(doc_id)
        if not doc:
            return {"ok": False, "error": f"Unknown doc_id '{doc_id}'"}
        lines = doc["text"].splitlines()

        def _extract(marker: str) -> list[str]:
            m_low = marker.lower().strip()
            # Pass 1: prefer clause definition lines starting with marker (e.g. "8.2 ", "C2 ", "第8条")
            for i, ln in enumerate(lines, start=1):
                s_low = ln.strip().lower()
                if s_low.startswith(m_low) or s_low.startswith(f"第{m_low}"):
                    lo = max(0, i - 1)
                    hi = min(len(lines), i + 3)
                    return [f"L{k+1}: {lines[k]}" for k in range(lo, hi)]
            # Pass 2: substring fallback
            for i, ln in enumerate(lines, start=1):
                if m_low in ln.lower():
                    lo = max(0, i - 1)
                    hi = min(len(lines), i + 3)
                    return [f"L{k+1}: {lines[k]}" for k in range(lo, hi)]
            return []

        a_lines = _extract(clause_a)
        b_lines = _extract(clause_b)
        return {
            "ok": True,
            "doc_id": doc_id,
            "clause_a_marker": clause_a,
            "clause_a_excerpt": "\n".join(a_lines) or "(not found)",
            "clause_b_marker": clause_b,
            "clause_b_excerpt": "\n".join(b_lines) or "(not found)",
            "override_note": (
                "If Clause B appears in a later-dated signed Supplementary Agreement / handwritten addendum, "
                "Clause B supersedes conflicting printed terms in Clause A."
            ),
        }


def export_annotated_docx_bytes(
    title: str,
    original_text: str,
    redlines: list[dict[str, Any]],
    author: str = "LegalAgent Harness",
) -> bytes:
    """Generate a real OOXML .docx with native Word Track Changes (<w:del>/<w:ins>) & margin comments."""
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    comment_entries: list[str] = []
    para_xml_list: list[str] = []

    def _p(text: str, bold: bool = False) -> str:
        rpr = "<w:rPr><w:b/></w:rPr>" if bold else ""
        return f"<w:p><w:r>{rpr}<w:t xml:space=\"preserve\">{xml_escape(text)}</w:t></w:r></w:p>"

    para_xml_list.append(_p(f"【AI 法务审查修订稿（含 Track Changes 与批注）】{title}", bold=True))
    para_xml_list.append(_p(f"审查人：{author}   导出时间：{timestamp}   修订条数：{len(redlines)} 条"))
    para_xml_list.append(_p("=" * 68))

    # Redline section with genuine <w:del>, <w:ins>, and <w:commentRangeStart>/<w:commentReference>
    for idx, item in enumerate(redlines, start=1):
        cid = str(idx)
        clause = str(item.get("clause") or f"条款 #{idx}")
        severity = str(item.get("severity") or "high").upper()
        old_txt = str(item.get("original_text") or item.get("original") or "")
        new_txt = str(item.get("proposed_text") or item.get("revised") or "")
        rationale = str(item.get("rationale") or item.get("legal_basis") or "")

        para_xml_list.append(_p(f"[{severity}] {clause}", bold=True))
        rev_p = (
            "<w:p>"
            f"<w:commentRangeStart w:id=\"{cid}\"/>"
            f"<w:del w:id=\"{idx * 2 - 1}\" w:author=\"{xml_escape(author)}\" w:date=\"{timestamp}\">"
            f"<w:r><w:delText xml:space=\"preserve\">{xml_escape(old_txt)}</w:delText></w:r>"
            "</w:del>"
            f"<w:ins w:id=\"{idx * 2}\" w:author=\"{xml_escape(author)}\" w:date=\"{timestamp}\">"
            f"<w:r><w:t xml:space=\"preserve\">  ⇒  {xml_escape(new_txt)}</w:t></w:r>"
            "</w:ins>"
            f"<w:commentRangeEnd w:id=\"{cid}\"/>"
            f"<w:r><w:commentReference w:id=\"{cid}\"/></w:r>"
            "</w:p>"
        )
        para_xml_list.append(rev_p)
        comment_entries.append(
            f"<w:comment w:id=\"{cid}\" w:author=\"{xml_escape(author)}\" w:date=\"{timestamp}\" w:initials=\"LA\">"
            f"<w:p><w:r><w:t xml:space=\"preserve\">[{severity}] {xml_escape(clause)} — {xml_escape(rationale)}</w:t></w:r></w:p>"
            "</w:comment>"
        )

    para_xml_list.append(_p(""))
    para_xml_list.append(_p("【附：原合同文本快照】", bold=True))
    for line in (original_text or "").splitlines()[:200]:
        para_xml_list.append(_p(line))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(para_xml_list)
        + "<w:sectPr/></w:body></w:document>"
    )
    comments_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        + "".join(comment_entries)
        + "</w:comments>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/comments.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments" Target="comments.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/comments.xml", comments_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
    return buf.getvalue()
