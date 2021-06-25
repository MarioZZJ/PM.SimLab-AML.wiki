# 回归分析与Logistic回归

## 线性回归

回归分析：学习目标是一个连续函数

### 基本原理

目标：给定数据集$D=\{(\boldsymbol{x_1},y_1),(\boldsymbol{x_2},y_2),...,(\boldsymbol{x_m},y_m)\}$ ，其中$\boldsymbol{x_i}=(x_{i1};x_{i2};...x_{id}), \ y_i \in \R$，学习一个线性模型以尽可能准确地预测实值输出标记，即学习得到$f(x_i)\approx y_i$

* 离散属性处理：
  * 有“序”关系：连续化为属性值
  * 无“序”关系：有k个属性值则转换为k维向量

### 单一属性的线性回归

* 目标： $f(x)=wx_i+b$ 使得 $f(x_i)\approx y_i$
* 参数/模型估计
* 问题：最小化均方误差

$$
\begin{align}
E_{(w^\star,b^\star)} &= \arg \min\limits_{(w,b)}\sum\limits_{i=1}^m (f(x_i)-y_i)^2 \\
&= \arg \min\limits_{(w,b)}\sum\limits_{i=1}^m (y_i-wx_i-b)^2
\end{align}
$$

求函数 $E_{(w,b)}=\sum\limits_{i=1}^m(y_i-wx_i-b)^2$ 取最小值时的参数

——方法：最小二乘估计

$E$ 分别对 $w$ , $b$ 求偏导，令结果等于 0，得到解 
$$
w = \dfrac{\sum\limits_{i=1}^my_i (x_i-\bar{x})}{\sum\limits_{i=1}^{m}x_i^2 - \frac{1}{m}\left(\sum\limits_{i=1}^m x_i\right)^2} \ \ \ \
b = \dfrac{1}{m}\sum\limits_{i=1}^m (y_i-wx_i) \\
\bar{x} = \dfrac{1}{m} \sum\limits_{i=1}^m x_i
$$
求解 $w$ , $b$ 使 $E_{(w,b)}$ 最小化的过程称为线性回归模型的最小二乘“参数估计”



### 多元线性回归

将线性回归推广到更一般的情形：样本由 $d$ 个属性描述，试图学得 $f(\boldsymbol{x}_i)=w^T\boldsymbol{x}+b$ 使得 $f(\boldsymbol{x}_i)\approxeq y_i$  

用向量表示：

* 参数向量 $\hat{\boldsymbol{w}}=(\boldsymbol{w};b)$

* 数据向量

$$
\bold{X}=\left(
\begin{matrix}
  x_{11} & x_{12} & \cdots & x_{1d} & 1 \\
x_{21} & x_{22} & \cdots & x_{2d} & 1 \\
  \vdots & \vdots & \ddots & \vdots & \vdots \\
  x_{m1} & x_{m2} & \cdots & x_{md} & 1 \\
  \end{matrix}
  \right)=
  \left(
  \begin{matrix}
  x_1^T & 1 \\
  x_2^T & 1 \\
  \vdots & \vdots \\
  x_m^T & 1
  \end{matrix}
  \right) \\
  
  \boldsymbol{y} = (y_1;y_2;...;y_m)
$$

  标记写成向量形式，最小二乘法
$$
\boldsymbol{\hat{w}}^\star = \arg\min\limits_{\hat{w}} (\boldsymbol{y} - \bold{X}\boldsymbol{\hat{w}}^T)(\boldsymbol{y} - \bold{X}\boldsymbol{\hat{w}})
$$
此时也可令 $E_{\hat{w}}=(\boldsymbol{y} - \bold{X}\boldsymbol{\hat{w}})^T(\boldsymbol{y} - \bold{X}\boldsymbol{\hat{w}})$ ，然后对 $\hat{w}$ 求导，令为0可得最优解。

> 对应:watermelon:  (3.10)。可查看[南瓜书](https://datawhalechina.github.io/pumpkin-book/#/chapter3/chapter3?id=_310)对应得到矩阵求导微分相关知识

* 若 $X^TX$ 是满秩矩阵或正定矩阵
  *  $\hat{w}^\star = \bold{(X^TX)^{-1}X^T}\boldsymbol{y}$ 
  *  线性回归模型为 $f(\boldsymbol{\hat{x_i}}) = \boldsymbol{\hat{x_i}}^T \bold{(X^TX)^{-1}X^T}\boldsymbol{y}$ 
* 若 $X^TX$ 不是满秩矩阵
  * 考虑引入正则化、根据归纳偏好求解



### 多项式回归

* 一个因变量与一个或多个自变量间多项式的回归分析方法

* 回归分析实用性的理论基础：任意一个函数至少在一个较小的范围内都可以用多项式任意逼近

* 通过变量转换化为多元线性回归

  例如

  $z_1=x_1,z_2=x_2,z_3=x_1^2,z_4=x_2^2,z_5=x_1x_2$

  ↓

  $y=b_0+b_1z_1+b_2z_2+b_3z_3+b_4z_4+b_5z_5$

  多元线性回归实现`standRegres()` 8.1



### 局部加权线性回归（LWLR）

数据大致线性相关，但是存在一些扰动。

![image-20210412143945470](https://downloads.mariozzj.cn/img/typora/image-20210412143945470.png)

基本思路：LWLR 给待测点附近的每一个点赋予一定的权值。使用“核”来对附近的点赋予更高的权重
$$
J(w) = \dfrac{1}{n}\sum\limits_{i=1}^n \alpha_i(y_i-wx_i)^2=\dfrac{1}{n}\alpha||Y-Xw||^2
$$
其中 $\alpha$ 是权重的对角矩阵（阶数为样本点个数，是一个函数，点 $x_i$ 到预测点距离越大权重一般越小）。该矩阵为每个样本点初始化了一个权重，权重随样本点与待测点间的距离指数级衰减，

上式对 $w$ 偏导为 0，得到 $w=(X^T\alpha X)^{-1}X^T\alpha Y$ 

权重函数常取 $\alpha^{(i)} = \exp{\left(-\dfrac{(x^{(i)}-x)^2}{2k^2}\right)}$ （高斯核）

$k$ 一般由用户指定。下图举例不同的k可能出现的情况

![image-20210412145048051](https://downloads.mariozzj.cn/img/typora/image-20210412145048051.png?imageMogr2/thumbnail/!60p)

实现`lwlr()`  [实战p143]

每个点都要算，计算量较大



### 岭回归

问题：$X^TX$ 不是满秩矩阵：数据特征比样本多（此时求逆会有问题）

原理：在$X^TX$上加入一个$\lambda I$（对角矩阵）使其为非奇异矩阵，此时可以求逆

> $\lambda$ 为惩罚项，能够减少模型中不必要的参数。
>
> 当 $\lambda$ 很小时，系数接近普通回归；非常大时，所有系数缩减为 0.
>
> ![](http://download.mariozzj.cn/img/picgo/20210602102956.png)

$\hat{w}=(X^TX+\lambda I)^{-1}X^Ty$
$$
\arg\min\limits_w f(w)=\sum\limits_{i=1}^m (y_i-x_i^Tw)^w+\lambda\sum\limits_{i=1}^nw_i^2 \\
等价于
argmin f(w) = \sum\limits_{i=1}^m(y_i-x_i^Tw)2 \\s.t. \ \sum\limits_{j=1}^n w_j^2 \le t
$$

用途：

1. 最先用于处理特征数多于样本数的情况
2. 现在也用于在估计中加入误差，从而得到更好的估计

实现：`ridgeRegres()` [实战p147]



### 前向逐步回归

计算回归系数

**贪心算法**：迭代计算最佳回归系数

算法思路：

* 数据标准化，使其分布满足 0 均值和单位方差
* 在每轮迭代过程中：
  * 设置当前最小误差 lowestError 为+∞
  * 对每个特征：
    * 增大或缩小：
      * 改变一个系数得到一个新的 $w$
      * 计算新 $w$ 下的误差
      * 如果误差 Error 小于当前最小误差 lowestError：
        * 设置 $W_\text{best}$ 等于当前的 $w$ 
  * 将 $w$ 设置为新的 $W_\text{best}$ 



### 对数线性回归

原来是使模型预测值逼近 $y$ ，得到线性模型  $y=w^Tx +b$

考虑逼近 $y$ 的衍生物，如 $\ln{y}$，得到对数线性回归
$$
\ln{y} = w^Tx +b
$$

![image-20210412145638100](https://downloads.mariozzj.cn/img/typora/image-20210412145638100.png)

形式上是线性回归，实质上已是在求取输入空间到输出空间的非线性函数预测。

更一般地，考虑单调可微函数 $g(·)$ 令 $y=g^{-1}(w^T\boldsymbol{x}+b)$ ，得到的模型为“广义线性模型”。 $g(·)$ 称为联系函数。




## 树回归

### 线性回归的不足

* 现实问题非线性
* 仅用线性回归难以拟合所有样本（容易过拟合）
* 解决方法
  * 递归切分数据集，使子集适于用线性模型拟合
  * 树结构+回归
  * CART树



### CART回归树生成

#### 基本思路

* 给定训练数据集 $D=\{(x_1,y_1),(x_2,y_2),...,(x_N,y_N)\}$ 

* 设回归树将输入空间划分为 $m$ 个单元 $R_1,R_2,...,R_m$ 并且每个单元 $R_m$ 上有一个固定的输出 $C_m$ ，则回归树可表示为
  $$
  f(x) = \sum\limits_{m=1}^M c_mI \ \ (x\in R_m)
  $$

* 由平方误差 $\sum\limits_{x_i\in m} (y_i-f(x_i))^2$ 最小准则，可知每个单元 $R_m$ 上的最优输出值 $\hat{c_m} = \text{ave}(y_i|x_i \in R_m)$ 



#### 最小二乘回归树生成算法

* 输入：训练数据集 $D$ ;

* 输出：回归树 $f(x)$。

* 在训练数据集所在的输入空间中，递归地将每个区域划分为两个子区域并决定每个子区域上的输出值，构建二叉决策树：

  * 选择最优切分变量 $j$ 和切分点 $s$ ，求解
    $$
    \min\limits_{j,s}\left[\min\limits_{c_1}\sum\limits_{x\in R_1(j,s)}(y_i-c_1)^2 + \min\limits_{c_2}\sum\limits_{x\in R_2(j,s)}(y_i-c_2)^2\right]
    $$
    遍历变量 $j$ ，对固定的切分变量 $j$ 扫描切分点 $s$ ，选择使式达到最小值的 $(j,s)$ 对。

  * 用选定的 $(j,s)$ 对划分区域并决定相应的输出值：
    $$
    R_1(j,s) = \{x|x^{(j)} \le s\}, \ R_2(j,s) = \{x|x^{(j)} \gt s\} \\
    \hat{c}_m = \dfrac{1}{N_m} \sum\limits_{x_i \in R_m(j,s)} y_i, \ \ x\in R_m, \ \ m=1,2
    $$

  * 继续对两个子区域调用以上两步，直至满足停止条件。

  * 将输入空间划分为 $M$ 个区域 $R_1, R_2, ..., R_M$ ，生成决策树：
    $$
    f(x) = \sum\limits_{m=1}^M c_mI \ \ (x\in R_m)
    $$

实现：代码9-1 9-2



### CART回归树剪枝

#### 基本方法

* 从决策树底端开始不断剪枝直至根节点，形成子树序列
* 通过交叉验证法测试子树序列选取最优子树



#### 简化算法：

[可以多参考统计学习方法]

- 基于已有的树切分测试数据：
  - 如果存在任一子集是一棵树，则在该子集递归剪枝过程
  - 计算将当前两个叶节点合并后的误差
  - 计算不合并的误差
  - 如果合并会降低误差的话，就将叶节点合并

实现：9-3



### 模型树

原叶子节点为一个集合，模型树叶节点为分段线性函数

可解释性较好、模型准确度高



## Logistic回归

### 广义线性模型

* 一般形式：
  $$
  y=g^{-1}(w^Tx+b)
  $$
   $g(·)$ 称为联系函数，是单调可微的函数

  对数线性回归是 $g(·)=ln(·)$ 的特例

* 用线性模型做分类：利用函数 $g(·)$ 联系分类标记与线性回归模型预测值



### 二分类任务与线性回归

* 输出标记 $y\in \{0,1\}$ 

* 预测值 $z = \boldsymbol{w}^T\boldsymbol{x}+b$ 

* 寻找可能的联系函数

  * 预测值大于0就判为正例，小于0则判为负例，预测值为0值则可以任意判别

  * 可能的函数：单位阶跃函数
    $$
    y =  
    \left\{
    \begin{align}
    0, &z\lt 0 \\
    0.5, &z=0 \\
    1, &z \gt 0
    \end{align}
    \right.
    $$

  * 单位阶跃函数缺点：不连续

替代阶跃函数：Sigmoid函数（是一类函数，呈S型。可以默认指Logistic函数：
$$
y = \dfrac{1}{1+e^{-z}}
$$
优点：单调可微，任意阶可导

![image-20210412151833585](https://downloads.mariozzj.cn/img/typora/image-20210412151833585.png)

单位阶跃函数与sigmoid函数的比较



### Logistic回归

 $y=\dfrac{1}{1+e^{-z}}$ 变为 $y=\dfrac{1}{1+e^{-(w^Tx+b)}}$  

优点：

* 对分类可能性建模，无需事先假设数据分布

* 可得到“类别”的近似概率预测
* 可直接应用现有数值优化算法求取最优解



**对数几率**：样本作为正例的几率对数

> y: 正例可能性 1-y: 负例可能性；比值称为几率

$$
\ln{\dfrac{y}{1-y}=w^Tx+b} \\
\ln{\dfrac{p(y=1|x)}{p(y=0|x)}=w^Tx+b} \\
p(y=1|x) = \dfrac{e^{w^Tx+b}}{1+w^Tx+b} , p(y=0|x) =  \dfrac{1}{1+w^Tx+b}
$$



### 多项 Logistic 回归

之前的Logistic回归模型是二项分类模型，用于二类分类；

推广至多分类，设 $Y=\{1,2,\cdots,k\}$，回归模型为
$$
Ｐ(Y=k|x) = \dfrac{\exp{(w_kx)}}{1+\sum\limits_{i=1}^{K-1}\exp{(w_kx)}}, \ （k=1,2,...,K-1） \\
P(Y=K|x) = \dfrac{1}{1+\sum\limits_{k=1}^{K-1}\exp(w_k x)} \\ 
x \in \bold{R}^{n+1} , \ w_k \in \bold{R}^{n+1}
$$



### 模型参数估计：极大似然法

* 给定数据集 $\{(\boldsymbol{x}_i,y_i)\}_{i=1}^m$ ，$y\in \{0,1\}$，可应用极大似然估计法估计模型参数

* 设 $g(z) = \dfrac{1}{1+e^{-z}}, \ h_w(x) = g(w^Tx)=\dfrac{1}{1+e^{-w^Tx}}$ 

  设$P(y=1|x;w)=h_w(x)$ 则 $P(y=0|x;w)=1-h_w(x)$ ， $P(y|x;w) = (h_w)^y(1-h(x))^{1-y}$ 

* 则似然函数 $L(w)=\prod\limits_{i=1}^m P(y_i|x_i;w) = \prod\limits_{i=1}^m (h_w(x_i))^{y_i}(1-h_w(x_i))^{1-y_i}$ 

* 对数似然函数 $l(w) = \log L(w) = \sum\limits_{i=1}^m (y_i \log{(h_w(x_i))})+(1-y_i)\log(1-h_w(x_i))$ 

* 对 $l(w)$ 求极大值，可得 $w$ 的估计值。这样，问题就变成了以对数似然函数为目标函数的最优化问题。

* Logistic回归学习中通常采用梯度下降法和拟牛顿法求解极大似然：

  * 假设 $w$ 的极大似然估计值是 $\hat{w}$，那么学习到的 Logistic 回归模型为
    $$
    P(Y=1|X) = \dfrac{\exp(\hat{w}^Tx)}{\exp(\hat{w}^Tx)+1}\\
    P(Y=0|X) = \dfrac{\exp(1}{\exp(\hat{w}^Tx)+1}
    $$

>  不用最小二乘法的原因：不是凸函数



## 梯度下降算法

快速求解一阶连续可导函数的极值



### 梯度下降：最速下降

* 函数$J(\theta)$ 在 $\theta_k$ 点增长最快的方向是 $J(\theta)$ 在 $\theta_k$ 的梯度
* 迭代：选取适当的初值 $\theta=\theta_0$ ，以负梯度方向不断迭代更新x
* 局部最优，对凸函数能达到全局最优



算法：求一阶连续可导函数 $J(\theta)$ 的极小值

1. 给定精度 $\epsilon_1, \epsilon_2 \gt 0$ ，令 $k=0$ ，选取初始点 $\theta_0$。
2. 计算函数 $J(\theta_k)$ 和梯度 $\nabla J(\theta_k)$ 。
3. 判断是否满足条件 $|\nabla J(\theta_k)| \le \epsilon_1$ ，若满足转8
4. 计算最佳步长 $\alpha_k$ （缺省为 $\alpha$  ）
5. 令 $\theta_{k+1} = \theta_k - \alpha_k \nabla J(\theta_k)$ 
6. 判断是否满足 $|J(\theta_{k+1})-J(\theta_k)| \le \epsilon_2$ ，若满足转8
7. 令 $k = k+1$ ，转2.
8. 输出结果，结束。

最佳步长 $\alpha_k$ （缺省为 $\alpha$ ）——学习率



### 学习率设置

![image-20210412162405980](https://downloads.mariozzj.cn/img/typora/image-20210412162405980.png)

* 过小：迭代很慢；过大：剧烈震荡，错过极值

* 对损失函数收敛的影响

* 实际应用：

  * 选取合适的学习率

  * 运行过程中动态调整
  * 手动调整
  * 策略调整



### 算法调优

* 学习率选择：收敛慢则增大，收敛快则减小
* 初始值选择：用不同初始值，避免陷入局部最优
* 标准化：加快迭代速度



两个图（一元、二元梯度下降）



### 实际应用中的算法

* 批量梯度下降
  * 选取全部样本数据，耗时长
* 随机梯度下降
  * 随机挑选一个样本数据，计算简单，不一定得到最优解
* 小批量梯度下降
  * 挑选小批量样本数据：性能折中，常用。
* 转梯度上升求解极大值
  * 求极大值时，将梯度更新方向转向



#### 梯度上升

伪代码：

- 每个回归系数初始化为1
- 重复R次
- 计算整个数据集的梯度
- 使用alpha × gradient更新回归系数的向量
- 返回回归系数

实现：5-1



#### 伪随机梯度上升

随机梯度上升算法可以写成如下的伪代码：

- 所有回归系数初始化为1

* 对数据集中每个样本
  * 计算该样本的梯度
  * 使用alpha × gradient更新回归系数值

* 返回回归系数值

实现：5-3

改进：5-4



### 处理数据缺失特征值

* 使用可用特征的均值
* 使用特殊值，如-1
* 忽略有缺失值的样本
* 使用相似样本的均值
* 使用另外的机器学习算法预测缺失值



# 