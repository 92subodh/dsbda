import pandas as pd
df = pd.read_csv("Dataset_Facebook.csv")
df.head(3)
# creating data subsets
subset1 = df[['page total likes','Type','Category','Post Month']]
subset2 = df[['Post Weekday','Post Hour','Paid']]
display(subset1)
display(subset2)

#merging data
merged_data = pd.concat([subset1, subset2], axis=1)
display(merged_data)

# sorting data
sorted_data = df.sort_values(by='page total likes', ascending=False)
display(sorted_data)

# transposing data
transposed_data = df.head(5).transpose()
display(transposed_data)

# shape and reshape data
print("Original shape:", df.shape)
reshaped_data = pd.melt(
    df,
    id_vars=['Type'],
    value_vars=['comment', 'like'],
    var_name='Engagement_Metric',
    value_name='Count'
)

print("\nReshaped Data (Long Format):")
display(reshaped_data.head(5))
df.head()