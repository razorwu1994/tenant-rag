import 'dotenv/config'
import { BedrockRuntimeClient, InvokeModelCommand } from '@aws-sdk/client-bedrock-runtime'
import pg from 'pg'

const db = new pg.Client({ connectionString: process.env.DATABASE_URL })

// 1. 测试数据库连接
await db.connect()
const bedrock = new BedrockRuntimeClient({ region: process.env.AWS_REGION })

const sentences = [
	'informed consent in clinical trials',
	'patient agreement before joining a study',
	'medical device recall procedure',
	'how to bake bread',
]

// TODO 1：把 hello.ts 里第 2 段的 InvokeModelCommand 包成函数，参数是 text，返回 number[]
type Dimension = 1024 | 256
async function embed(text: string, dimensions: Dimension = 1024): Promise<number[]> {
	const embRes = await bedrock.send(
		new InvokeModelCommand({
			modelId: process.env.BEDROCK_EMBED_MODEL_ID,
			contentType: 'application/json',
			accept: 'application/json',
			body: JSON.stringify({
				inputText: text,
				dimensions,
				normalize: true,
			}),
		}),
	)
	const embedding = JSON.parse(new TextDecoder().decode(embRes.body)).embedding
	return embedding
}

// TODO 2：内积 = 对应位置相乘再求和
function dot(a: number[], b: number[]): number {
	let sum = 0
	for (let i = 0; i < a.length; i++) {
		sum += a[i] * b[i]
	}
	return sum
}

// TODO 3：向量长度 = 自己和自己内积再开根号
function norm(a: number[]): number {
	let sum = 0
	for (let i = 0; i < a.length; i++) {
		sum += a[i] * a[i]
	}
	return Math.sqrt(sum)
}

// TODO 4：余弦相似度 = dot(a,b) / (norm(a) * norm(b))
function cosine(a: number[], b: number[]): number {
	return dot(a, b) / (norm(a) * norm(b))
}

const vectors = await Promise.all(sentences.map(sentence => embed(sentence, 1024)))

// TODO 5：两层循环 i < j，把每一对的 cosine 和 dot 都算出来，用 console.table 打印
for (let i = 0; i < vectors.length; i++) {
	const vectorA = vectors[i]
	for (let j = i + 1; j < vectors.length; j++) {
		const vectorB = vectors[j]
		const [sA, sB] = [sentences[i], sentences[j]]
		console.log(sA, '-', sB)

		// COSINE
		console.table(cosine(vectorA, vectorB))
		// DOT
		console.table(dot(vectorA, vectorB))
		console.log(norm(vectorA))
		console.log(norm(vectorB))
	}
}

// number[] → '[0.1,0.2,...]'，pgvector 直接认这个格式
const toVec = (v: number[]) => JSON.stringify(v)

const sql = `
  SELECT $1::vector <=> $2::vector AS cos_dist,
         $1::vector <#> $2::vector AS neg_ip,
         $1::vector <-> $2::vector AS l2`

// const rowsOut = []
// for (let i = 0; i < vectors.length; i++) {
// 	for (let j = i + 1; j < vectors.length; j++) {
// 		const { rows } = await db.query(sql, [toVec(vectors[i]), toVec(vectors[j])])
// 		const r = rows[0]
// 		const c = cosine(vectors[i], vectors[j])
// 		const d = dot(vectors[i], vectors[j])

// 		rowsOut.push({
// 			pair: `${i + 1}-${j + 1}`,
// 			cos_dist: Number(r.cos_dist).toFixed(6),
// 			'1 - cosine': (1 - c).toFixed(6),
// 			neg_ip: Number(r.neg_ip).toFixed(6),
// 			'-dot': (-d).toFixed(6),
// 			l2: Number(r.l2).toFixed(6),
// 			'sqrt(2-2cos)': Math.sqrt(2 - 2 * c).toFixed(6),
// 		})
// 	}
// }
// console.table(rowsOut)

// 把所有句子对按余弦相似度从高到低排
function rankPairs(vs: number[][]) {
	const out: { pair: string; score: number }[] = []
	for (let i = 0; i < vs.length; i++)
		for (let j = i + 1; j < vs.length; j++)
			out.push({ pair: `${i + 1}-${j + 1}`, score: cosine(vs[i], vs[j]) })
	return out.sort((a, b) => b.score - a.score)
}

const v1024 = await Promise.all(sentences.map(s => embed(s, 1024)))
const v256 = await Promise.all(sentences.map(s => embed(s, 256)))

const r1024 = rankPairs(v1024)
const r256 = rankPairs(v256)

console.table(
	r1024.map((x, k) => ({
		名次: k + 1,
		'1024 维': `${x.pair}  ${x.score.toFixed(3)}`,
		'256 维': `${r256[k].pair}  ${r256[k].score.toFixed(3)}`,
	})),
)

const sameOrder = r1024.every((x, k) => x.pair === r256[k].pair)
console.log('排名是否完全一致：', sameOrder)

await db.end()
