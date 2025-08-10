import pandas
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score,precision_score,recall_score,  f1_score
from sklearn.model_selection import train_test_split
'''
 The following is the starting code for path1 for data reading to make your first step easier.
 'dataset_1' is the clean data for path1.
'''
with open('behavior-performance.txt','r') as f:
    raw_data = [x.strip().split('\t') for x in f.readlines()]
df = pandas.DataFrame.from_records(raw_data[1:],columns=raw_data[0])
df['VidID']       = pandas.to_numeric(df['VidID'])
df['fracSpent']   = pandas.to_numeric(df['fracSpent'])
df['fracComp']    = pandas.to_numeric(df['fracComp'])
df['fracPlayed']  = pandas.to_numeric(df['fracPlayed'])
df['fracPaused']  = pandas.to_numeric(df['fracPaused'])
df['numPauses']   = pandas.to_numeric(df['numPauses'])
df['avgPBR']      = pandas.to_numeric(df['avgPBR'])
df['stdPBR']      = pandas.to_numeric(df['stdPBR'])
df['numRWs']      = pandas.to_numeric(df['numRWs'])
df['numFFs']      = pandas.to_numeric(df['numFFs'])
df['s']           = pandas.to_numeric(df['s'])
dataset_1 = df
#print(dataset_1[15620:25350].to_string()) #This line will print out the first 35 rows of your data

#PROMPT 1
#the next 4 lines are a filtering technique to get rid of the outliers
valid_fracSpent=(dataset_1['fracSpent']>=0)&(dataset_1['fracSpent']<=5)
valid_fracComp =(dataset_1['fracComp'] >=0)&(dataset_1['fracComp'] <=1)
valid_fracPaused= (dataset_1['fracPaused'] >=0)& (dataset_1['fracPaused']<= 5)
cleaned_data = dataset_1[valid_fracSpent & valid_fracComp & valid_fracPaused].copy()

watching_features = ['fracSpent','fracComp', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs']
#lets group stuents based on their userID and count the number of unique videos each student watched:
video_count_per_student = cleaned_data.groupby('userID')['VidID'].nunique()
#we select the students who watched above 5 videos:
qualified_students= video_count_per_student[video_count_per_student>=5].index.tolist()
#the previous line will give us a list of student ids who watched 5 videos at least
data_to_clustered= cleaned_data[cleaned_data['userID'].isin(qualified_students)]
#group the qualified students based on their id and find the mean of the data of from all the videos a particular qualified student watched
behavior= data_to_clustered.groupby('userID')[watching_features].mean()
#Prevent outliers from ruining the results:
for feature in watching_features:
    upper_limit=behavior[feature].quantile(0.99)
    behavior[feature]=behavior[feature].clip(upper=upper_limit)
#preparing the data before using KMeans by scaling it
scaler=StandardScaler()
data_scaling= scaler.fit_transform(behavior)
#Applying k means algorithm to the data by choosing 3 clusters:
kmeans= KMeans(n_clusters = 3, random_state=123)
#we apply kmeans on our scaled data and add the cluster label column to our data
behavior['cluster']= kmeans.fit_predict(data_scaling)
#Display the average featues of each cluster to evaluate how well KMeans clustered the data
print("Display the average features for each cluster")
print(behavior.groupby('cluster').mean())

#PROMOPT2:
#we will find the average student performance through all the videos they watched
avg_performance= data_to_clustered.groupby('userID')['s'].mean()
#we will add the average quiz performance of each student to their other averaged features: to create a prediction_dataset
prediction_data = behavior.merge(avg_performance, on='userID')
# Now we have our data set ready to split it between dependents and independents variables:
#here is the indpendent variables(watching video features that express student behavior)
x= prediction_data[watching_features]
#here is the averaged performance of each student on their quiz
y= prediction_data['s']
#splitting data into training and testing:
x_train, x_test,y_train, y_test= train_test_split(x, y, test_size=0.2, random_state=100)

#model WITHOUT CLUSTER
model_without_cluster= LinearRegression()
model_without_cluster.fit(x_train,y_train)
predict_without_cluster =model_without_cluster.predict(x_test)
mse_without_cluster= mean_squared_error(y_test, predict_without_cluster)

#model WITH CLUSTER
#Adding cluster column to other watching fetures
x_cluster=pandas.get_dummies(prediction_data[watching_features + ['cluster']],columns=['cluster'])
y_cluster= prediction_data['s']
#split training and testing dataset
x_train_c,x_test_c, y_train_c, y_test_c= train_test_split(x_cluster, y_cluster, test_size=0.2, random_state=132)
model_with_cluster= LinearRegression()
model_with_cluster.fit(x_train_c, y_train_c)
predict_with_cluster=model_with_cluster.predict(x_test_c)
mse_with_cluster =mean_squared_error(y_test_c, predict_with_cluster)

#Comparison of mean squared eror values with and without clusters:
print("MSE without cluster is",mse_without_cluster)
print("MSE with cluster is", mse_with_cluster)

#PROMPT 3:
unique_vids= cleaned_data['VidID'].unique().tolist()
#a loop that goes through each video
collective_accuracy={}
for vid in unique_vids:
    #gets the data related toonly one video at a time
    one_video_data=cleaned_data[cleaned_data['VidID'] == vid].copy()
    #specify the dependent and independent variables
    x_video= one_video_data[watching_features]
    y_video= one_video_data['s']
    #split data into train and test:
    x_vid_train, x_vid_test,y_vid_train, y_vid_test = train_test_split(x_video,y_video,test_size=0.2, random_state=123)
    #applying logsitic regression:
    model_pred =LogisticRegression(max_iter=1000)
    model_pred.fit(x_vid_train, y_vid_train)
    predict_video =model_pred.predict(x_vid_test)
    #Metrics
    accuracy=accuracy_score(y_vid_test,  predict_video)
    precision= precision_score(y_vid_test,predict_video,zero_division=0)
    recall= recall_score(y_vid_test,predict_video,zero_division=0)
    f1 =f1_score(y_vid_test, predict_video,zero_division=0)


    #keep accuracy of each video in the dictionary
    collective_accuracy[vid]= accuracy

    # Print results of our metrics
    print("Video {}: Accuracy= {:.4f}".format(vid, accuracy))
    print("Video {}: Precision= {:.4f}".format(vid, precision))
    print("Video {}:Recall = {:.4f}".format(vid,recall))
    print("Video {}:F1={:.4f}".format(vid,f1))


avg_accuracy=sum(collective_accuracy.values())/len(collective_accuracy)
print(f"\nAverage Accuracy across videos: {avg_accuracy:.4f}\n")



