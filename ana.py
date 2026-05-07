
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ABtest=pd.read_csv("D:/ab_test_final/ab_test_dataset.csv")
ABtest.head()

#数据清洗
##缺失值
print(ABtest.isnull().sum())#缺失值
print(ABtest.duplicated().sum())#重复值

#group:缺失--表明未进入实验分流，不纳入分析范围，直接剔除
#click_time:nan为正常，因为是未点击用户。
#referral_source:先补充unknown保留信息
ABtest=ABtest.dropna(subset=['group']).copy()
ABtest['referral_source']=ABtest['referral_source'].fillna('unknown')
## 异常值
print(ABtest['session_time'].describe())
for col in ['group','click','device_type','referral_source']:
    print(ABtest[col].unique())
ABtest['group']=ABtest['group'].replace({'Exp':'exp','a':'con','A ':'con','con ':'con'})
ABtest['device_type']=ABtest['device_type'].replace({'Desktop':'desktop','MOBILE':'mobile'})
ABtest['referral_source']=ABtest['referral_source'].replace({'seach':'search',' Social ':'social'})

#检查
print(ABtest.isnull().sum())#缺失值
for col in ['group','click','device_type','referral_source']:
    print(ABtest[col].unique())

##极端异常值
print(ABtest['session_time'].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
#箱线图--确实存在极端异常值
sns.boxplot(y=ABtest['session_time'], ax=axes[0])
plt.show()
#删除异常记录
#IQR法则--Q3+3*IQR
Q1 = ABtest['session_time'].quantile(0.25)
Q3 = ABtest['session_time'].quantile(0.75)
IQR = Q3 - Q1
print(f"Q1={Q1}, Q3={Q3}, IQR={IQR}")

# 使用 3倍 IQR（你之前给出的值 23.9793 对应 multiplier=3）
multiplier = 3
lower = Q1 - multiplier * IQR
upper = Q3 + multiplier * IQR
print(f"下界={lower}, 上界={upper}")

# 检查有多少数据超出上界
outliers_upper = ABtest[ABtest['session_time'] > upper]
print(f"超过上界的样本数: {len(outliers_upper)}")
print(f"超过上界的最大值为: {outliers_upper['session_time'].max() if len(outliers_upper) > 0 else 'None'}")

abtest = ABtest[(ABtest['session_time'] >= lower) & (ABtest['session_time'] <= upper)]
print(f"原始数据行数: {len(ABtest)}")
print(f"清洗后行数: {len(abtest)}")
print(f"删除行数: {len(ABtest) - len(abtest)}")


#数据类型转化
abtest['click'] = abtest['click'].astype('bool')
abtest['group'] = abtest['group'].astype('category')
abtest['device_type'] = abtest['device_type'].astype('category')
abtest['referral_source'] = abtest['referral_source'].astype('category')

#检查流量配比
abtest['group'].value_counts()

### 确定目标、假设、核心指标+护栏指标
核心指标：点击率
H0：点击率无明显差异
H1：点击率有明显差异
护栏指标：会话时长不应该显著下降；各设备的点击率不应该出现显著负向波动

#了解数据分布特征--EDA分析
#核心指标概览
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']        # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False          # 解决负号 '-' 显示为方块的问题
def eda_analysis(df):
    summary=df.groupby('group').agg({
        'click':['count','sum','mean','std'],
        'session_time':['mean','median','std']
    })#按‘group’将数据分组，对每个组agg（）聚合
    print(summary)

#分层分析--按设备类型
    device_analysis=df.groupby(['group','device_type'])['click'].agg(['count','mean'])
    print(f'设备分层：{device_analysis}')

#分层分析--流量
    source_analysis=df.groupby(['group','referral_source'])['click'].agg(['count','mean'])
    print(f'流量来源分层{source_analysis}')
##可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
#点击率对比
    click_rate = df.groupby('group')['click'].mean()
    axes[0,0].bar(click_rate.index, click_rate.values, color=['#1f77b4', '#ff7f0e'])
    axes[0,0].set_title('点击率对比 (Click Rate)')
    axes[0,0].set_ylabel('转化率')
   # 会话时长分布
    df[df['group']=='exp']['session_time'].hist(alpha=0.5, label='exp', bins=30, ax=axes[0,1])
    df[df['group']=='con']['session_time'].hist(alpha=0.5, label='con', bins=30, ax=axes[0,1])
    axes[0,1].set_title('会话时长分布')
    axes[0,1].legend()
    # 设备类型分布
    device_cross = pd.crosstab(df['device_type'], df['group'], normalize='columns')
    device_cross.plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_title('设备类型分布（分组内占比）')
    ###pd.crosstab(df['group'], df['device_type']):输出每个 group 下不同 device_type 的用户数量;normalaize-归一化
    # 流量来源分布
    source_cross = pd.crosstab(df['referral_source'], df['group'], normalize='columns')
    source_cross.plot(kind='bar', ax=axes[1,1])
    axes[1,1].set_title('流量来源分布（分组内占比）')

    plt.tight_layout()#自动调整子图（subplot）及其周围元素的布局
    plt.savefig('D:/ab_test_final//ab_test_eda.png', dpi=150)
    plt.show()

eda_analysis(abtest)

###统计检验设计
#检验方法选择
二元--z统计量

"""from statsmodels.stats.power import zt_ind_solve_power
from statsmodels.stats.proportion import proportions_ztest

def power_analysis(p_ctrl, mde, alpha=0.05, power=0.8):

    p_ctrl: 对照组基准转化率
    mde: 最小可检测效应（Minimum Detectable Effect）
    alpha: 显著性水平
    power: 统计功效（1-β）

    p_exp = p_ctrl * (1 + mde)
    effect_size = abs(p_exp - p_ctrl) / np.sqrt((p_ctrl*(1-p_ctrl) + p_exp*(1-p_exp))/2)

    n = zt_ind_solve_power(effect_size=effect_size, alpha=alpha, power=power, ratio=1)
    print(f"基准转化率: {p_ctrl:.3f}")
    print(f"预期实验组转化率: {p_exp:.3f}")
    print(f"MDE: {mde:.1%}")
    print(f"每组所需样本量: {int(n):,}")
    print(f"总样本量: {int(n*2):,}")
    return int(n)

# 假设对照组转化率5%，期望检测10%相对提升（即0.5%绝对提升）
required_n = power_analysis(p_ctrl=0.05, mde=0.10)"""

#各组用户数
alpha=0.05
power=0.8
n_exp=abtest.query('group=="exp"').shape[0]
n_con=abtest.query('group=="con"').shape[0]

exp_clicks=abtest[abtest['group']=='exp']['click'].sum()
con_clicks=abtest[abtest['group']=='con']['click'].sum()
#z检验
count = np.array([exp_clicks, con_clicks])
nobs = np.array([n_exp, n_con])
z_stat, p_value = proportions_ztest(count, nobs,alternative='two-sided')
#置信区间
p_exp = exp_clicks / n_exp
p_con = con_clicks / n_con
relative_lift = (p_exp - p_con) / p_con
#效应量
cohens_h = 2 * (np.arcsin(np.sqrt(p_exp)) - np.arcsin(np.sqrt(p_con)))
print(f"实验组: {exp_clicks}/{n_exp} = {p_exp:.4f} ({p_exp:.2%})")
print(f"对照组: {con_clicks}/{n_con} = {p_con:.4f} ({p_con:.2%})")
print(f"绝对提升: {p_exp - p_con:.4f} ({(p_exp - p_con):.2%})")
print(f"相对提升: {relative_lift:.2%}")
print(f"Z统计量: {z_stat:.4f}")
print(f"P值: {p_value:.6f}")
print(f"Cohen's h (效应量): {cohens_h:.4f}")

if p_value < alpha:
    print(f"\n √ 结果显著 (p < {alpha})：两组存在显著差异")
else:
    print(f"\n × 结果不显著 (p >= {alpha})：无法拒绝原假设")
if relative_lift > 0.02:  # 假设2%相对提升为业务显著阈值
    print(" 业务显著：提升幅度超过最小业务阈值")
else:
        print(" 业务不显著：提升幅度低于最小业务阈值")

#护栏指标检验
from scipy import stats
def guardrail_analysis(df):
    print("=== 护栏指标检验 ===")

    # 1. 会话时长检验（不应显著下降）
    exp_time = df[(df['group']=='exp') & (df['session_time'] > 0)]['session_time']
    con_time = df[(df['group']=='con') & (df['session_time'] > 0)]['session_time']

    t_stat, p_time = stats.ttest_ind(exp_time, con_time)
    print(f"会话时长: 实验组{exp_time.mean():.2f}min vs 对照组{con_time.mean():.2f}min | p={p_time:.4f}")
    if p_time < 0.05 and exp_time.mean() < con_time.mean():
        print("   警告：实验组会话时长显著下降！")

    # 3. 各来源流量稳定性
    for source in df['referral_source'].unique():
        source_df = df[df['referral_source']==source]
        exp_ratio = (source_df['group']=='exp').mean()
        if abs(exp_ratio - 0.5) > 0.1:
            print(f"   {source}来源分组比例失衡: {exp_ratio:.1%}")

guardrail_analysis(abtest)
