### command to start docker 

``` docker compose up --build ```

### verify the setup

```docker exec -it pgvector-db psql -U postgres -d example_db```


## 补概念

**把下面4句话都生成 embedding，两两算一遍余弦相似度，看看结果和你的直觉是否一致。**

- “informed consent in clinical trials”
- “patient agreement before joining a study”
- “medical device recall procedure”
- “how to bake bread”

“patient agreement before joining a study”
跟
“informed consent in clinical trials”
最相似

“medical device recall procedure”
稍微跟上面两个相似

“how to bake bread”
最远

最后一句 接近0吧
