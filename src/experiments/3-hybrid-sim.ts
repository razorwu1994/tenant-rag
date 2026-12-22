import 'dotenv/config'
import { BedrockRuntimeClient, InvokeModelCommand } from '@aws-sdk/client-bedrock-runtime'
import pg from 'pg'

// ───────── 已写好：和前两个实验相同，不用改 ─────────
const bedrock = new BedrockRuntimeClient({ region: process.env.AWS_REGION })
const db = new pg.Client({ connectionString: process.env.DATABASE_URL })
db.connect()
async function embed(text: string): Promise<number[]> {
	const res = await bedrock.send(
		new InvokeModelCommand({
			modelId: process.env.BEDROCK_EMBED_MODEL_ID,
			contentType: 'application/json',
			accept: 'application/json',
			body: JSON.stringify({ inputText: text, dimensions: 1024, normalize: true }),
		}),
	)
	return JSON.parse(new TextDecoder().decode(res.body)).embedding
}

// 向量已归一化，所以内积 = 余弦相似度
const cosine = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0)

const docs = [
	{
		name: 'Part 11',
		text: '21 CFR Part 11 sets requirements for electronic records and electronic signatures, including audit trails.',
	},
	{
		name: 'Part 820',
		text: '21 CFR Part 820 describes quality system requirements for medical device manufacturers.',
	},
	{
		name: '电子系统',
		text: 'Clinical trial data stored in electronic systems should be validated and access-controlled.',
	},
	{
		name: 'IDE',
		text: 'An investigational device exemption (IDE) allows a device to be used in a clinical study.',
	},
	{
		name: '召回',
		text: 'A medical device recall is initiated when a device is defective or poses a health risk. Firms should notify FDA and affected customers promptly.',
	},
]

const queries = [
	'What does 21 CFR Part 11 require?',
	'What is an IDE?',
	'What should a company do when a device has to be recalled?',
]

// TODO 1：向量排名
//   给 query 和每个 doc 生成 embedding，算 cosine，按分数从高到低排
//   返回 doc 的下标，例如 [1, 0, 2, 3, 4]
//   注意：docs 的 embedding 只算一次，三个 query 共用
const queriesVecs = await Promise.all(queries.map(embed))
const docVecs = await Promise.all(docs.map(({ text }) => embed(text)))
function vectorRank(queryVec: number[], docVecs: number[][]): number[] {
	const docEmbeds = docVecs.map((docVec, docId) => ({
		docId: docId,
		score: cosine(queryVec, docVec),
	}))
	return docEmbeds.sort((a, b) => b.score - a.score).map(item => item.docId)
}

// TODO 2：关键词排名（交给 Postgres 算，不用建表）
//   对每个 doc 执行：
//   SELECT to_tsvector('english', $1) @@ <tsquery> AS matched,
//          ts_rank_cd(to_tsvector('english', $1), <tsquery>) AS rank
//   <tsquery> 有两种写法：
//     AND（所有词都要出现）：plainto_tsquery('english', $2)
//     OR （出现一个就行）  ：replace(plainto_tsquery('english', $2)::text, ' & ', ' | ')::tsquery
//   只保留 matched 为 true 的，按 rank 从高到低排，返回 doc 的下标
//   注意：结果可能是空数组 []，这是正常的
async function keywordRank(query: string, mode: 'AND' | 'OR'): Promise<number[]> {
	// 1. 根据 mode 选 tsquery 的写法（这里只是拼 SQL 片段，$2 仍然是参数）
	const tsquery =
		mode === 'AND'
			? `plainto_tsquery('english', $2)`
			: `replace(plainto_tsquery('english', $2)::text, ' & ', ' | ')::tsquery`

	const sql = `
    SELECT to_tsvector('english', $1) @@ ${tsquery} AS matched,
           ts_rank_cd(to_tsvector('english', $1), ${tsquery}) AS rank`

	// 2. 逐个 doc 去问 Postgres：匹配吗？得几分？
	const scored: { doc: number; rank: number }[] = []
	for (let i = 0; i < docs.length; i++) {
		const { rows } = await db.query(sql, [docs[i].text, query])

		// 3. 只保留匹配的
		if (rows[0].matched) {
			scored.push({ doc: i, rank: rows[0].rank })
		}
	}

	// 4. 按分数从高到低排，只返回下标
	return scored.sort((a, b) => b.rank - a.rank).map(s => s.doc)
}

// TODO 3：RRF（Reciprocal Rank Fusion，倒数排名融合）
function rrf(rankings: number[][], k = 60): { doc: number; score: number }[] {
	// 对每个 ranking 里的每个 doc，score[doc] += 1 / (k + 名次)
	// 注意：名次从 1 开始，而数组下标从 0 开始
	// 最后按 score 从高到低返回
	const docScoreMap = {} as Record<number, number>
	for (const ranking of rankings) {
		ranking.map((doc, rank) => {
			docScoreMap[doc] = (docScoreMap[doc] ?? 0) + 1 / (k + rank + 1)
			//rank 从0 开始，名次从1开始
		})
	}
	const result = Object.entries(docScoreMap)
		.map(([doc, score]) => ({
			doc: parseInt(doc),
			score,
		}))
		.sort((a, b) => {
			return b.score - a.score
		})
	return result
}

// 某个 doc 在一个排名里是第几名；没进排名就显示 '-'
function place(ranking: number[], doc: number): number | '-' {
	const index = ranking.indexOf(doc)
	return index === -1 ? '-' : index + 1
}

async function result() {
	for (let q = 0; q < queries.length; q++) {
		// 1. 先把所有排名都算好
		const vec = vectorRank(queriesVecs[q], docVecs)
		const and = await keywordRank(queries[q], 'AND')
		const or = await keywordRank(queries[q], 'OR')
		const rrfOr = rrf([vec, or])
		const rrfAnd = rrf([vec, and])

		// 2. 再合成一张表：每个 doc 一行，每种方法一列
		const table = rrfOr.map(({ doc, score }) => ({
			文档: docs[doc].name,
			余弦: cosine(queriesVecs[q], docVecs[doc]).toFixed(3),
			向量: place(vec, doc),
			AND: place(and, doc),
			OR: place(or, doc),
			'向量+OR': place(
				rrfOr.map(r => r.doc),
				doc,
			),
			'得分(OR)': score.toFixed(4),
			'向量+AND': place(
				rrfAnd.map(r => r.doc),
				doc,
			),
			'得分(AND)': rrfAnd.find(r => r.doc === doc)!.score.toFixed(4),
		}))

		console.log(`\n${queries[q]}`)
		console.table(table)
	}
}

result()
	.then(() => {})
	.catch(err => {
		console.log(err)
	})
	.finally(() => {
		db.end()
	})

// // 召回问题：假设向量把不相关的 doc 0 排第一，正确答案 doc 4 排第二
// const badVec = [0, 4, 3, 1, 2]
// console.table(rrf([badVec, [4, 3, 1]])) // 向量 + OR
// console.table(rrf([badVec, []])) // 向量 + AND

// db.end()
