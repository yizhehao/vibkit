# Street Fighter II Web Recreation Spec

## Why
用户希望以**单个 HTML 文件**还原经典街机游戏《街头霸王 II》(Street Fighter II)，开箱即玩、点击即运行，无需任何构建工具、包管理器、网络请求或本地服务器。这是对经典格斗游戏的致敬式复刻，目标是「越还原越好」。

## What Changes
- 新增单个自包含 HTML 文件 `street-fighter-2.html`，包含全部 HTML/CSS/JS，零外部依赖
- 渲染层使用 **Vanilla JavaScript + Canvas 2D API**（避免 CDN 依赖，保证离线双击可运行）
- 实现完整游戏流程：标题画面 → 模式选择 → 角色选择 → VS 前导 → 战斗 → 回合结算 → 最终胜负
- 实现隆 (Ryu) 与肯 (Ken) 两位经典角色，以**程序化像素艺术**风格绘制
- 实现完整格斗系统：移动、跳跃、蹲下、防御、6 种普通攻击（轻/中/重拳 + 轻/中/重脚）
- 实现三大经典必杀技：波动拳、升龙拳、龙卷旋风脚
- 实现三局两胜回合制、99 秒计时、血条 + 伤害滞后条、回合胜利标记
- 实现 AI 对手（单人模式）与本地双人对战模式
- 还原经典 HUD 与演出文字：ROUND / FIGHT! / K.O. / YOU WIN! / TIME UP / DOUBLE K.O.

## Impact
- Affected specs: 无（全新独立交付物，workspace 当前为 vibkit Python 项目，与本次任务完全无关）
- Affected code: 新增 `/workspace/street-fighter-2.html` 单文件，不修改、不影响任何现有文件

## ADDED Requirements

### Requirement: 单文件零依赖可运行
系统 SHALL 输出单个自包含 HTML 文件，用户双击即可在浏览器中运行，不依赖任何 CDN、外部脚本、字体、图片资源、构建工具或本地服务器。

#### Scenario: 离线运行
- **WHEN** 用户在完全断网环境下双击 HTML 文件
- **THEN** 游戏完整加载并可立即对战，无任何 console 报错或资源 404

### Requirement: 完整游戏流程画面
系统 SHALL 提供以下画面并按序流转：标题画面（"Street Fighter II" 字样 + 闪烁 "PRESS START"）→ 模式选择（1P vs CPU / 1P vs 2P）→ 角色选择（至少 Ryu 与 Ken 可选）→ VS 前导画面 → 战斗 → 回合结算 → 最终胜利画面。

#### Scenario: 标题画面
- **WHEN** 游戏启动
- **THEN** 显示经典配色标题与闪烁 "PRESS START" 提示
- **AND** 按任意确认键进入模式选择

### Requirement: 角色与像素美术
系统 SHALL 至少实现 Ryu 与 Ken 两位角色，以程序化像素艺术风格绘制；每位角色须具备可辨识的关键帧姿态：站立、行走、跳跃、蹲下、出拳（轻/中/重）、出脚（轻/中/重）、被击、防御、波动拳、升龙拳、龙卷旋风脚、胜利。

#### Scenario: 角色识别
- **WHEN** 玩家选择 Ryu 或 Ken
- **THEN** 战斗中角色以可辨识的视觉特征呈现：Ryu = 白色道服 + 红色头带 + 赤脚；Ken = 红色道服 + 金色头发 + 赤脚，与原作视觉记忆点一致

### Requirement: 格斗操作
系统 SHALL 支持以下操作（默认 P1 键位，P2 在双人模式下使用独立键位对称映射）：
- 移动：左右行走、上跳、下蹲
- 防御：站立/蹲下后方向防御
- 普通攻击：轻拳/中拳/重拳、轻脚/中脚/重脚
- 必杀技输入识别（0.4 秒方向序列缓冲）：
  - 波动拳：↓ ↘ → + 拳
  - 升龙拳：→ ↓ ↘ + 拳
  - 龙卷旋风脚：↓ ↙ ← + 脚

#### Scenario: 必杀技触发
- **WHEN** 玩家在 0.4 秒内依次输入 ↓、↘、→ 并按下任意拳键
- **THEN** 角色释放波动拳飞行道具，向前飞行直至命中或离场，命中造成对应伤害

### Requirement: 战斗规则
系统 SHALL 实现三局两胜制：每回合 99 秒倒计时；血量先归零者判负；时间到时血量多者胜；双方同时归零为 Double K.O. 并重赛该回合；先取 2 胜者赢得整局。

#### Scenario: 回合结束
- **WHEN** 任一方血量归零
- **THEN** 显示 "K.O." 演出文字，短暂停顿后进入下一回合或最终胜负画面

### Requirement: HUD
系统 SHALL 在战斗画面顶部还原经典 HUD：左右两侧血条（带角色姓名）、中央倒计时数字、血条下方的回合胜利标记。血条须实现"伤害滞后条"效果——主血条立即减少，白色滞后条缓慢追赶至当前血量。

#### Scenario: 血条与伤害滞后
- **WHEN** 角色受到伤害
- **THEN** 主血条立即减少，白色滞后条以较慢速率追赶，形成经典视觉反馈

### Requirement: AI 对手
系统 SHALL 在单人模式下提供合理难度的 AI：会主动接近、出招、防御、跳跃躲避、偶尔使用必杀技，避免完全无脑或不可击败。

#### Scenario: AI 决策
- **WHEN** CPU 与玩家距离较远
- **THEN** CPU 主动接近或释放波动拳
- **WHEN** 玩家发动攻击且 CPU 在防御范围
- **THEN** CPU 有一定概率进行防御或反击

### Requirement: 双人本地对战
系统 SHALL 提供 1P vs 2P 本地共享键盘对战模式，P1 与 P2 使用不冲突的独立键位。

#### Scenario: 双人模式
- **WHEN** 玩家在模式选择画面选择 "VS PLAYER"
- **THEN** 进入双人共享键盘对战，双方键位独立、互不干扰

### Requirement: 性能与渲染
系统 SHALL 以 60 FPS 稳定运行，使用 requestAnimationFrame + 固定时间步长更新逻辑；画布保持 4:3 复古比例并自适应窗口大小；所有键盘输入延迟低于一帧。

#### Scenario: 帧率稳定
- **WHEN** 在主流现代浏览器（Chrome/Edge/Firefox）中运行
- **THEN** 动画流畅无卡顿，必杀技与连段判定准确

### Requirement: 演出文字
系统 SHALL 在合适时机显示经典演出文字：回合开始 "ROUND X" + "FIGHT!"、击倒 "K.O."、时间到 "TIME UP"、双方同归 "DOUBLE K.O."、整局胜利 "YOU WIN!" / "YOU LOSE!"。

#### Scenario: 演出触发
- **WHEN** 回合开始
- **THEN** 中央依次显示 "ROUND 1" 与 "FIGHT!" 后双方才能行动
