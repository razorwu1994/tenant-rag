import 'dotenv/config'
import pg from 'pg'
import {
	BedrockRuntimeClient,
	InvokeModelCommand,
	ConverseCommand,
} from '@aws-sdk/client-bedrock-runtime'

const bedrock = new BedrockRuntimeClient({ region: process.env.AWS_REGION })
const db = new pg.Client({ connectionString: process.env.DATABASE_URL })

// 1. 测试数据库连接
await db.connect()
const { rows } = await db.query('SELECT version()')
console.log('数据库连接成功：', rows[0].version)

// 2. 测试 embedding（Titan V2）
const embRes = await bedrock.send(
	new InvokeModelCommand({
		modelId: process.env.BEDROCK_EMBED_MODEL_ID,
		contentType: 'application/json',
		accept: 'application/json',
		body: JSON.stringify({
			inputText: 'informed consent in clinical trials',
			dimensions: 1024,
			normalize: true,
		}),
	}),
)
const embedding = JSON.parse(new TextDecoder().decode(embRes.body)).embedding

console.log('embedding 维度：', embedding.length)

// 3. 测试对话模型（用 Converse API，以后换别的模型也不用改代码）
const chatRes = await bedrock.send(
	new ConverseCommand({
		modelId: process.env.BEDROCK_CHAT_MODEL_ID,
		messages: [{ role: 'user', content: [{ text: '用一句话解释什么是 RAG。' }] }],
		inferenceConfig: { maxTokens: 200 },
	}),
)
console.log('模型回答：', chatRes.output?.message?.content?.[0]?.text)

await db.end()
