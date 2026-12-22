import 'dotenv/config'
import { BedrockRuntimeClient, InvokeModelCommand } from '@aws-sdk/client-bedrock-runtime'

// const db = new pg.Client({ connectionString: process.env.DATABASE_URL })

// 1. 测试数据库连接
// await db.connect()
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

// 一份「文档」，三段话题完全不同
const paragraphs = [
	'Sponsors must obtain informed consent from each subject before enrollment. The consent form should describe risks, benefits and alternatives in plain language.',
	'A medical device recall is initiated when a device is defective or poses a health risk. Firms should notify FDA and affected customers promptly.',
	'Premarket submissions should include a cybersecurity threat model and a software bill of materials (SBOM) for the device.',
]
const repeatitive = [
	'A medical device recall is initiated when a device is defective or poses a health risk. Firms should notify FDA and affected customers promptly.',
	'A medical device recall is initiated when a device is defective or poses a health risk. Firms should notify FDA and affected customers promptly.',
	'A medical device recall is initiated when a device is defective or poses a health risk. Firms should notify FDA and affected customers promptly.',
]
const wholeDoc = paragraphs.join('\n\n')
const query = 'What should a company do when a device has to be recalled?'
const wholeRepeatDoc = repeatitive.join('\n\n')
// TODO 1：给 query、wholeDoc、每个 paragraph 分别生成 embedding
const queryEmbeddings = await embed(query, 1024)
const wholeDocEmbeddings = await embed(wholeDoc, 1024)
const paraEmbeddings = await Promise.all(paragraphs.map(para => embed(para, 1024)))

// TODO 2：打印 query 和 wholeDoc 的相似度，
//         再打印 query 和每个 paragraph 的相似度
console.table('query-wholedoc')
console.table(cosine(queryEmbeddings, wholeDocEmbeddings).toFixed(3))

let p = 0
for (let paraEmbd of paraEmbeddings) {
	console.table(`query-para : ${p++}`)
	console.table(cosine(queryEmbeddings, paraEmbd).toFixed(3))
}

// TODO 3（切太小）：把第 2 段按句号拆成两句，分别算和 query 的相似度。
//         第二句「Firms should notify...」单独看还像在讲召回吗？
const split = [
	'A medical device recall is initiated when a device is defective or poses a health risk.',
	'Device recall: Firms should notify FDA and affected customers promptly.',
]
for (let splt of split) {
	const ebd = await embed(splt)
	console.table(cosine(queryEmbeddings, ebd).toFixed(3))
}

console.log('repeat doc - query')
console.table(cosine(await embed(wholeRepeatDoc), queryEmbeddings).toFixed(3))

// db.end()
