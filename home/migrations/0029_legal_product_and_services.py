"""Rewrites the Privacy Policy and Terms of Service to cover the whole business.

0023 seeded real copy, but it described one thing: the hosted node editor. The
company also sells project work and hosting (see `services/defaults.py` - web,
mobile and desktop development, data analytics, machine learning, DevOps, and
Docker-based application hosting), and none of that was covered: no engagement
or deliverable terms, no IP assignment, no fees-and-invoicing clause, and
nothing about the client data we hold as an operator when we host or build
someone else's application.

So both documents are now split explicitly:

  * the Platform - the visual node editor at ruzivoflow.com and the Windows
    desktop app, sold self-serve on the Starter/Pro/Enterprise plans
    (`pricing/defaults.py`);
  * Professional Services and Hosting - contracted work quoted per engagement.

Everything factual is still drawn from the codebase: Google Gemini behind the AI
assistant (node_editor/ai_assistant), Paystack charging in ZAR
(pricing/gateways), Google sign-in through django-allauth with JWT pairs held in
browser storage, Tawk.to for support chat, Celery workers executing workflows
and the scheduler running them on a schedule (node_editor/scheduler), and the
profile fields on accounts.ExtendedUser.

Punctuation is plain ASCII throughout, as in 0023, so the copy survives any
encoding round-trip. Editors own it from here: it is ordinary rich text in the
Legal panel of the home page. The leading document title is deliberately absent
- /privacy-policy and /terms-of-service render their own <h1> (see
home/views.py), so a heading here would only duplicate it.
"""

import json
import uuid

from django.db import migrations


LAST_UPDATED = "8 December 2026"


PRIVACY_POLICY = """
<p><b>Last updated:</b> {updated}</p>

<p>This Privacy Policy explains how Ruzivoflow ("Ruzivoflow", "we", "us" or
"our") collects, uses, shares and protects personal information.</p>

<p>It covers everything we do:</p>
<ul>
<li><b>Our website</b> - the public pages at ruzivoflow.com, including our
documentation and blog.</li>
<li><b>The Platform</b> - the Ruzivoflow visual node editor, which you use in
your browser or through the Ruzivoflow desktop app for Windows, to build
workflows that produce and deliver recurring reports.</li>
<li><b>Professional Services</b> - software we design and build for clients:
web, mobile and desktop applications, data analytics, machine learning and AI,
and DevOps and cloud infrastructure work.</li>
<li><b>Hosting</b> - our Docker-based application hosting, where we deploy and
run an application on your behalf.</li>
</ul>
<p>Together we call these the "Services".</p>

<p>We are based in South Africa and process personal information in line with
the Protection of Personal Information Act 4 of 2013 ("POPIA"). If you are in
the European Economic Area or the United Kingdom, we also aim to meet the
standards of the General Data Protection Regulation ("GDPR").</p>

<h2>1. Two different roles</h2>
<p>Which parts of this policy apply to you depends on the role we are playing.</p>
<ul>
<li><b>We are the responsible party</b> (the "controller") for information about
our own visitors, account holders and clients: who you are, how you use the
Platform, what you pay us, and what you ask us for support. Sections 2 to 12
describe that.</li>
<li><b>We are an operator</b> (a "processor") for personal information that
belongs to someone else and reaches us only because we host their application or
build software for them - their customers, staff or records. We process that on
our client's instructions and for no purpose of our own. Section 7 describes
that, and it is the section that governs if the two ever conflict.</li>
</ul>

<h2>2. Information we collect</h2>

<h3>2.1 Information you give us</h3>
<ul>
<li><b>Account details:</b> username, email address, and a password that we
store only as a salted hash. If you sign in with Google, we receive your basic
Google profile and email address instead of a password.</li>
<li><b>Profile details:</b> optional information you choose to add, such as your
name, company name, phone number, physical address, date of birth, gender and a
profile picture.</li>
<li><b>Billing details:</b> your selected plan, billing cycle and payment
history. Card details are entered on our payment provider's own checkout page.
We never see or store your full card number.</li>
<li><b>Enquiries and project information:</b> what you tell us when you ask
about services or hosting - your contact details, your requirements, and
whatever you share with us so we can scope and quote the work.</li>
<li><b>Support messages:</b> anything you send us by email, by phone or through
the chat widget on our site.</li>
</ul>

<h3>2.2 Content you create or upload on the Platform</h3>
<ul>
<li><b>Workflows:</b> the nodes, connections, settings, schedules and Python
code that make up the workflows you build.</li>
<li><b>Files and data:</b> spreadsheets, CSV files, JSON files, images and other
documents you upload so that a workflow can process them, plus the reports and
other outputs your workflows produce.</li>
<li><b>Connection details:</b> the addresses, database names and credentials you
enter so a workflow can reach a database, an API or a mailbox of yours.
Credentials are stored for the sole purpose of running your workflow.</li>
<li><b>Run history:</b> a log of each workflow run - when it started, which
steps ran, how long they took, whether they succeeded, and any error
messages.</li>
</ul>
<p>We treat your workflows, credentials and uploaded files as confidential. We
do not sell them, and we do not use them to train any machine learning model of
our own.</p>

<h3>2.3 Information collected automatically</h3>
<ul>
<li><b>Technical data:</b> IP address, browser and device type, operating
system, pages viewed and timestamps, recorded in ordinary server logs.</li>
<li><b>Authentication events:</b> sign-in attempts and token refreshes, kept as
a security audit trail.</li>
<li><b>Local storage:</b> after you sign in, your browser or the desktop app
stores a session token so that you stay signed in. Clearing your browser storage
or signing out removes it.</li>
</ul>

<h2>3. How we use your information</h2>
<ul>
<li>To create and administer your account and keep you signed in.</li>
<li>To run the Platform: storing your workflows, executing them on our servers
when you ask or on the schedule you set, producing your reports, and emailing
them to the recipients you choose.</li>
<li>To process payments, manage subscriptions and apply plan limits.</li>
<li>To quote, deliver and support professional services and hosting
engagements, and to invoice for them.</li>
<li>To answer support requests and communicate about the Services, including
notices about security, billing or material changes.</li>
<li>To monitor, secure, debug and improve the Services.</li>
<li>To comply with legal obligations and to establish, exercise or defend legal
claims.</li>
</ul>

<h3>Our lawful basis</h3>
<p>We process personal information because it is necessary to perform our
contract with you (providing the Services), because we have a legitimate
interest in operating and securing them, because you have consented (for
optional features such as the AI assistant), or because the law requires it.</p>

<h2>4. Artificial intelligence features</h2>
<p>The Platform includes an optional AI assistant that can plan workflows and
draft Python code. When you use it, the prompt you write and the relevant data
you attach - which may include column names and sample rows from your file - are
sent to <b>Google Gemini</b> so that a response can be generated. That
processing is subject to Google's terms and privacy commitments for its AI
services.</p>
<p>If you would prefer that your data is not sent to a third-party model, simply
do not use the AI assistant features. Every other part of the Platform works
without them.</p>
<p>AI output can be wrong. Review anything the assistant produces before you
rely on it.</p>

<h2>5. Payments</h2>
<p>Paid plans are billed in South African Rand (ZAR) through <b>Paystack</b>,
our payment provider. When you pay, Paystack collects and processes your card or
banking details directly under its own privacy policy. Ruzivoflow receives only
confirmation of the outcome, the amount, the currency and a reference for the
transaction. Professional services and hosting are normally invoiced instead,
and we keep the billing records that tax and company law require.</p>

<h2>6. Who we share information with</h2>
<p>We do not sell your personal information. We share it only with service
providers who help us run Ruzivoflow, and only as far as they need it:</p>
<ul>
<li><b>Google</b> - sign-in with Google, and the Gemini model behind the AI
assistant.</li>
<li><b>Paystack</b> - payment processing for paid plans.</li>
<li><b>Tawk.to</b> - the live chat widget on our public pages.</li>
<li><b>Hosting and infrastructure providers</b> - the servers, databases,
container platforms and backups that store your account, your workflows and the
applications we host.</li>
<li><b>Professional advisers</b> - accountants, auditors and lawyers, where they
need it to advise us.</li>
</ul>
<p>A workflow of yours may also send data outward - to a database, an API or an
email recipient you configure. Those destinations are your choice, and what the
receiving party does with the data is governed by your relationship with
them.</p>
<p>We may also disclose information where the law requires it, to enforce our
Terms of Service, to protect the rights or safety of our users or the public, or
as part of a merger, acquisition or sale of assets - in which case we will tell
you before your information becomes subject to a different privacy policy.</p>

<h2>7. Client data: when we act as an operator</h2>
<p>When we host your application, or when we build or maintain software for you,
we may process personal information that belongs to your business and relates to
your customers, staff or records. For that information you are the responsible
party and we are your operator. In those cases:</p>
<ul>
<li>we process it only to provide the agreed services, on your documented
instructions, and never for our own purposes;</li>
<li>we keep it confidential and limit access to the people who need it to do
the work;</li>
<li>we apply the security measures described in section 9, and we will help you
respond to a request from a data subject or a regulator;</li>
<li>we use sub-processors - principally our infrastructure providers - and
remain responsible for the work they do for us;</li>
<li>we will notify you without undue delay if we become aware of a security
compromise affecting your data, so that you can meet your own notification
duties;</li>
<li>on request, or when our engagement ends, we will return or delete the data,
subject to anything the law requires us to keep.</li>
</ul>
<p>You remain responsible for having a lawful basis for the information you give
us, for your own privacy notice to the people it concerns, and for telling us
promptly if an instruction changes. Where POPIA or the GDPR requires a written
processing agreement, these terms serve as one unless we sign a separate
one.</p>

<h2>8. International transfers</h2>
<p>Some of the providers above process information outside South Africa. Where
that happens, we rely on the recipient being subject to laws or binding
agreements that give your information a level of protection comparable to
POPIA.</p>

<h2>9. Security</h2>
<p>We protect the Services with measures including encrypted connections
(HTTPS), hashed passwords, signed session tokens with a limited lifetime, access
controls that keep one account's workflows separate from another's, isolated
containers for each hosted application, backups, and regular updates.</p>
<p>No online service can promise perfect security. Please use a strong, unique
password and tell us immediately if you believe your account has been
compromised.</p>

<h2>10. How long we keep information</h2>
<ul>
<li><b>Account and profile:</b> for as long as your account is open.</li>
<li><b>Workflows, uploaded files and run history:</b> until you delete them, or
until your account is deleted.</li>
<li><b>Project and hosting data:</b> for the duration of the engagement and a
reasonable handover period afterwards, unless we agree otherwise in
writing.</li>
<li><b>Billing records:</b> for as long as tax and company law require, which is
normally five years.</li>
<li><b>Server and audit logs:</b> for a short period for security and
troubleshooting.</li>
</ul>
<p>When you delete your account we delete or anonymise your personal
information, except where we must keep it to meet a legal obligation. Copies may
persist in encrypted backups for a limited period before being overwritten.</p>

<h2>11. Your rights</h2>
<p>Subject to the conditions in POPIA (and the GDPR where it applies), you
may:</p>
<ul>
<li>ask what personal information we hold about you and request a copy;</li>
<li>ask us to correct or complete information that is inaccurate;</li>
<li>ask us to delete information we no longer have grounds to keep;</li>
<li>object to processing based on our legitimate interests;</li>
<li>ask us to restrict processing while a dispute is resolved;</li>
<li>request your data in a portable format; and</li>
<li>withdraw consent at any time, without affecting processing already carried
out.</li>
</ul>
<p>Most of these you can do yourself from your profile page. For anything else,
contact us using the details below. If your request concerns information we hold
as an operator for one of our clients, we will refer you to that client, who is
the responsible party. You also have the right to complain to the Information
Regulator of South Africa
(<a href="https://inforegulator.org.za">inforegulator.org.za</a>).</p>

<h2>12. Cookies and similar technologies</h2>
<p>We keep this simple. We use browser storage to keep you signed in and to
remember interface preferences, and cookies that are strictly necessary for the
site to work. Our support chat provider sets its own cookies when the widget
loads. We do not run advertising trackers.</p>

<h2>13. Children</h2>
<p>The Services are not intended for children under 18, and we do not knowingly
collect their personal information. If you believe a child has given us personal
information, contact us and we will delete it.</p>

<h2>14. Changes to this policy</h2>
<p>We may update this policy as the Services develop. We will change the "Last
updated" date above, and for material changes we will give notice in the app or
by email before they take effect.</p>

<h2>15. Contact us</h2>
<p>For any privacy question, or to exercise a right listed above, contact our
Information Officer:</p>
<ul>
<li>Email: <a href="mailto:ruzivoflow@gmail.com">ruzivoflow@gmail.com</a></li>
<li>Phone: <a href="tel:+27658261000">065 826 1000</a></li>
<li>Address: Beach Club, Hermanus, Western Cape, South Africa</li>
</ul>
""".strip().format(updated=LAST_UPDATED)


TERMS_OF_SERVICE = """
<p><b>Last updated:</b> {updated}</p>

<p>These Terms of Service ("Terms") are an agreement between you and Ruzivoflow
("Ruzivoflow", "we", "us" or "our"). By creating an account, using our software,
or accepting a quote from us, you agree to them. If you do not agree, please do
not use the Services.</p>

<h2>1. What these Terms cover</h2>
<p>We sell three things, and these Terms cover all of them:</p>
<ul>
<li><b>The Platform</b> - the Ruzivoflow visual node editor, used in your
browser or through the Ruzivoflow desktop app for Windows. You lay out a
workflow on a canvas: read the files, databases and APIs you already use, clean
and combine the data, work out the numbers, draw charts, produce a finished PDF
or Word report, and email it to the people who need it - once, or on a
schedule.</li>
<li><b>Professional Services</b> - software we design and build for you: web,
mobile and desktop applications, data analytics, machine learning and AI, and
DevOps and cloud infrastructure work.</li>
<li><b>Hosting</b> - our Docker-based application hosting, where your
application runs in its own isolated container environment on our
infrastructure.</li>
</ul>
<p>Together these are the "Services". Part A applies to everyone. Part B applies
if you use the Platform. Part C applies if you buy professional services or
hosting. Part D applies to all of it.</p>

<h3>1.1 How the documents fit together</h3>
<p>If we sign a separate agreement, quotation, proposal, statement of work or
service schedule with you, that document and these Terms are read together. If
they conflict, the signed document wins for the engagement it describes, and
these Terms govern everything it does not cover.</p>

<h2>Part A - Terms for everyone</h2>

<h2>2. Your account</h2>
<ul>
<li>You must be at least 18 years old, or have the consent of a parent or
guardian, to use the Services.</li>
<li>You are responsible for the accuracy of your account details, for keeping
your password secure, and for everything done through your account.</li>
<li>Tell us promptly if you suspect unauthorised use of your account.</li>
<li>If you create an account or sign a quote for an organisation, you confirm
you are authorised to accept these Terms on its behalf, and "you" means that
organisation.</li>
</ul>

<h2>3. Acceptable use</h2>
<p>You agree not to:</p>
<ul>
<li>break any law, or infringe anyone's intellectual property or privacy
rights;</li>
<li>upload or process data you do not have the right to use;</li>
<li>upload malware, or use the Services to attack, probe or disrupt any
system;</li>
<li>attempt to reach another customer's account or data, or any part of our
infrastructure you are not authorised to use;</li>
<li>reverse engineer, decompile or copy our software, except to the extent the
law expressly allows;</li>
<li>resell or redistribute the Platform or hosting without our written
permission;</li>
<li>use automated means to place unreasonable load on the Services, or work
around the limits of your plan or hosting package;</li>
<li>send unsolicited bulk email through the Services, or use them to generate or
distribute unlawful, harmful, deceptive or abusive material.</li>
</ul>

<h2>4. Your content and your data</h2>
<p>You keep all rights in the workflows, files, data, credentials and code you
upload or create ("Your Content"). We claim no ownership over it.</p>
<p>You grant us a limited, non-exclusive, worldwide licence to host, store,
copy, transmit and process Your Content strictly so that we can provide the
Services to you - for example, running a workflow, storing a file, deploying
your application, or creating a backup. This licence ends when you delete the
content or close your account, apart from copies held briefly in routine
backups.</p>
<p>You are responsible for having the right to use Your Content, for the
lawfulness of the personal information in it, and for keeping your own copies of
anything important. Our handling of personal information is described in our
Privacy Policy.</p>

<h2>5. Our intellectual property</h2>
<p>The Platform, including its software, node library, design, documentation and
the Ruzivoflow name and logo, belongs to us and our licensors. These Terms give
you a limited, non-exclusive, non-transferable right to use the Services while
your account is in good standing, and nothing more. Deliverables from
professional services are dealt with separately in section 15.</p>
<p>If you send us feedback or a feature suggestion, we may use it to improve the
Services without obligation to you.</p>

<h2>Part B - Terms for the Platform</h2>

<h2>6. Plans, billing and refunds</h2>
<ul>
<li>We offer a free Starter plan and paid plans. The features and limits of each
plan are described on our pricing page, and some capabilities - scheduled runs,
API connections, custom Python and the AI assistant among them - are available
only on a paid plan.</li>
<li>Paid plans are billed in advance in South African Rand (ZAR) through our
payment provider, Paystack, on the monthly or annual cycle you choose.</li>
<li>Prices exclude any taxes that may apply unless we state otherwise.</li>
<li>Your plan stays active until the end of the period you paid for. You may
cancel at any time; cancellation stops future charges and takes effect at the
end of the current period.</li>
<li>Except where the law requires otherwise, payments already made are
non-refundable. If you believe you have been charged in error, contact us and we
will investigate.</li>
<li>We may change our prices. We will give reasonable notice before a change
affects your next renewal.</li>
<li>If a payment fails or is reversed, we may downgrade your account to the free
plan or suspend access until it is resolved. A downgrade may put you over the
limits of the lower plan, and workflows above those limits may stop
running.</li>
</ul>

<h2>7. Running workflows</h2>
<p>Workflows execute on our servers. Fair use applies: your plan sets how many
workflows you may keep and which capabilities you may use, and we may queue,
throttle or stop a run that consumes resources far beyond normal use or that
puts the Platform at risk for other customers. Where we can, we will tell you
first.</p>
<p>You are responsible for what your workflows do. That includes the
correctness of the figures in a report, the recipients a workflow emails, and
the systems it writes to. Test a workflow before you let it run unattended.</p>

<h2>8. Scheduled runs and delivery</h2>
<p>Scheduled runs are a best-effort service: we aim to run them at the time you
set, but a run may be delayed or missed because of maintenance, an outage, a
failure in a system your workflow depends on, or a problem in the workflow
itself. We do not guarantee that a scheduled report will be produced or
delivered at a particular time, and you should not rely on one alone for a
legal, regulatory or contractual deadline. Email delivery also depends on
providers outside our control.</p>

<h2>9. Connections, credentials and custom code</h2>
<p>When you connect a workflow to a database, an API or a mailbox, you confirm
you are entitled to access it and to use the data it returns, and you remain
bound by that provider's own terms. Keep your credentials up to date and remove
them when access should end.</p>
<p>Custom Python steps run code you supply. You are responsible for that code
and for anything it does, including the third-party packages it uses. We do not
review it for correctness or safety.</p>

<h2>10. AI features</h2>
<p>The Platform includes an optional AI assistant that can suggest workflows and
draft Python code. You should know that:</p>
<ul>
<li>your prompt and the data you attach are sent to a third-party model provider
(Google Gemini) to generate a response;</li>
<li>AI output can be inaccurate, incomplete or unsuitable, and you remain
responsible for reviewing and testing anything it produces before you rely on
it;</li>
<li>we make no promise that generated code or suggestions are correct, safe or
fit for any purpose;</li>
<li>you must not use the AI features to produce unlawful or harmful
material.</li>
</ul>

<h2>11. Desktop app</h2>
<p>We grant you a personal, revocable, non-exclusive licence to install and use
the Ruzivoflow desktop app on devices you control, subject to these Terms. The
desktop app connects to the same account and servers as the web app, and needs
an internet connection to run workflows. We may issue updates, and older
versions may stop working over time.</p>

<h2>Part C - Terms for professional services and hosting</h2>

<h2>12. How an engagement works</h2>
<ul>
<li>Work starts from a written quotation, proposal or statement of work that
describes the scope, the deliverables, the timeline and the fees. It becomes
binding when you accept it in writing.</li>
<li>Estimates of effort and dates are given in good faith on the information
available at the time. They are not fixed deadlines unless the engagement
document says so.</li>
<li>A change to the scope is handled as a change request: we tell you what it
does to the fees and the timeline, and we proceed once you approve it in
writing. We are not obliged to carry out work outside the agreed scope.</li>
<li>We may use subcontractors, and we remain responsible to you for their
work.</li>
</ul>

<h2>13. Fees, invoicing and payment</h2>
<ul>
<li>Fees are quoted in South African Rand and exclude VAT and other taxes unless
stated otherwise, as well as third-party costs such as domains, licences, app
store fees and cloud charges, which are for your account unless the quote
includes them.</li>
<li>We usually invoice a deposit before work begins and the balance on the
milestones set out in the quote. Hosting is invoiced in advance for each
period.</li>
<li>Invoices are payable within the period stated on them, 14 days if none is
stated. Late amounts may carry interest at the prescribed legal rate, and we may
pause work or suspend hosting on an overdue account after giving you
notice.</li>
<li>Until an invoice for a deliverable has been paid in full, the rights in that
deliverable stay with us (see section 15).</li>
</ul>

<h2>14. What we need from you</h2>
<p>Project work depends on you too. You agree to give us the access, data,
content, credentials, approvals and decisions we reasonably need, and to name
someone who can answer questions and sign off work. You confirm that anything
you give us - content, data, logos, licensed components - is yours to use for
this purpose. If a delay is caused by something on your side, the timeline and
fees may change, and we will tell you if so.</p>

<h2>15. Deliverables and intellectual property</h2>
<ul>
<li><b>Your deliverables.</b> Once we have been paid in full for an engagement,
the custom software, source code and other deliverables we built specifically
for you under it become yours, and we assign those rights to you.</li>
<li><b>What stays ours.</b> We keep everything we brought to the work: our
pre-existing software, the Platform, our tools, libraries, templates, know-how
and anything we develop generally rather than for you. Where a deliverable
includes any of it, we grant you a perpetual, non-exclusive, non-transferable
licence to use that part as built into your deliverable.</li>
<li><b>Open-source and third-party components.</b> Deliverables may include
open-source or licensed third-party components, which stay under their own
licences. We will tell you about any that materially restrict your use.</li>
<li><b>Our experience.</b> We may reuse the general skills, techniques and
non-confidential know-how gained during an engagement on other work.</li>
<li><b>Credit.</b> We may name you as a client and describe the work in general
terms, unless you ask us in writing not to.</li>
</ul>

<h2>16. Acceptance, warranty and maintenance</h2>
<p>When we deliver, you have the review period stated in the engagement
document - 10 business days if none is stated - to test the deliverable and tell
us in writing about anything that does not meet the agreed scope. We will fix
what does not. If we hear nothing in that period, or you put the deliverable
into live use, it counts as accepted.</p>
<p>For 30 days after acceptance we will fix, at no charge, defects that stop a
deliverable from working as the agreed scope describes. That warranty does not
cover changes you or a third party make, problems in systems or data outside our
control, new requirements, or ordinary support and upkeep. Continuing support,
maintenance and new features are separate work, under a maintenance agreement or
a new quote.</p>

<h2>17. Hosting</h2>
<ul>
<li><b>What we provide.</b> Deployment of your application into isolated Docker
containers on our infrastructure, with the features described in your hosting
package - which may include custom domains, SSL certificates, reverse proxy
configuration, environment variable management, database deployment, automated
deployments, monitoring and backups.</li>
<li><b>Resources and fair use.</b> Your package sets the resources available to
you. Sustained use beyond them, or use that degrades the service for others, may
be throttled, or may require a move to a larger package, which we will discuss
with you first.</li>
<li><b>Your application.</b> You remain responsible for your application's own
code, content, licences, data and security, and for keeping its dependencies
patched where that is your responsibility under the package.</li>
<li><b>Backups.</b> Where backups are included we take them on the agreed
schedule and will restore from the most recent usable copy on request. Backups
are not a substitute for your own copies, and we do not guarantee that every
restore will be complete or current to the moment of failure.</li>
<li><b>Availability.</b> We aim for high availability and will give reasonable
notice of planned maintenance, but we do not commit to an uptime percentage
unless a signed service level agreement says so.</li>
<li><b>Suspension.</b> We may suspend a hosted application without prior notice
if it is compromised, if it is being used to attack or abuse others, if it
threatens the stability or security of our infrastructure, or if the law
requires it. We will tell you as soon as we reasonably can and restore service
once the cause is resolved.</li>
<li><b>Leaving.</b> Either of us may end hosting by giving 30 days' written
notice, unless your package says otherwise. On request within 30 days of the
end, we will give you a copy of your application and its data in a reasonable
format; after that period we may delete it.</li>
</ul>

<h2>18. Confidentiality</h2>
<p>Each of us may learn confidential information about the other during an
engagement. Both of us agree to use it only for the engagement, to protect it
with reasonable care, to share it only with people who need it and are bound to
keep it confidential, and to return or destroy it on request. This does not
cover information that is public, that the recipient already knew or
independently developed, or that the law requires to be disclosed. These
obligations continue for three years after the engagement ends, and indefinitely
for anything that is a trade secret.</p>

<h2>Part D - Terms that apply to everything</h2>

<h2>19. Third-party services</h2>
<p>The Services work alongside third parties, including Google (sign-in and the
AI model), Paystack (payments), our support chat provider, and our hosting and
infrastructure providers. Their services are governed by their own terms and
privacy policies. We are not responsible for third-party services, and if you
connect a workflow or an application to an external provider you are responsible
for complying with that provider's terms.</p>

<h2>20. Availability, maintenance and support</h2>
<p>We work to keep the Services available and reliable, but we do not guarantee
uninterrupted access. We may carry out maintenance, and we may add, change or
remove features of the Platform. If we discontinue a material feature or the
Platform itself, we will give you reasonable notice so you can export your
work.</p>
<p>Support is provided by email and through the chat widget on our site, during
South African business hours. Paid plans and signed agreements may include
faster response targets.</p>

<h2>21. Suspension and termination</h2>
<p>You may stop using the Platform and delete your account at any time. We may
suspend or terminate your account, or pause an engagement, if you materially
breach these Terms, if your use puts the Services or other customers at risk, if
payment fails or is overdue, or if we are required to do so by law. Where it is
reasonable to do so, we will warn you first and give you a chance to put things
right.</p>
<p>After termination we will delete your data as described in our Privacy
Policy, and you remain liable for amounts already due for work performed.
Sections that by their nature should survive - including content ownership,
intellectual property, confidentiality, disclaimers, limitation of liability,
indemnity and governing law - continue to apply.</p>

<h2>22. Disclaimers</h2>
<p>To the maximum extent permitted by law, the Services are provided "as is" and
"as available". We do not warrant that they will be error-free, uninterrupted or
secure, or that results obtained from them will be accurate or reliable. We give
no warranty beyond the one in section 16 for professional services.</p>
<p>Ruzivoflow is a tool. Reports, figures, models and predictions it produces
depend on the data and the steps you give it, and decisions you take on the
basis of its output remain your responsibility. Nothing we provide is
accounting, tax, legal, financial or other professional advice.</p>

<h2>23. Limitation of liability</h2>
<p>To the maximum extent permitted by law, neither party is liable for indirect,
incidental, special or consequential loss, or for loss of profits, revenue,
goodwill or data, arising out of or relating to the Services.</p>
<p>Our total liability to you for all claims is limited:</p>
<ul>
<li>for the Platform, to the amount you paid us for it in the 12 months before
the claim arose, or ZAR 1 000 if you are on the free plan;</li>
<li>for a professional services or hosting engagement, to the fees you paid us
under that engagement in the 12 months before the claim arose.</li>
</ul>
<p>Nothing in these Terms excludes or limits liability that cannot lawfully be
excluded or limited, including liability for fraud, or your rights under the
Consumer Protection Act 68 of 2008 where it applies to you.</p>

<h2>24. Indemnity</h2>
<p>You agree to indemnify us against claims, losses and reasonable costs arising
from your breach of these Terms, your misuse of the Services, content or data
you give us that infringes someone else's rights, or an application of yours that
we host - except to the extent the claim is caused by us.</p>

<h2>25. Changes to these Terms</h2>
<p>We may update these Terms from time to time. We will change the "Last
updated" date above and, for material changes, give notice in the app or by
email before they take effect. Continuing to use the Services after a change
takes effect means you accept the updated Terms. A signed engagement document
keeps the terms in force when you signed it, unless we agree otherwise.</p>

<h2>26. Governing law and disputes</h2>
<p>These Terms are governed by the laws of the Republic of South Africa. Before
starting formal proceedings, please contact us so we can try to resolve the
matter informally. If we cannot, the courts of South Africa have jurisdiction,
without affecting any right you have to bring a claim in the courts of the
country where you live.</p>

<h2>27. General</h2>
<ul>
<li>These Terms, together with the Privacy Policy and any engagement document we
sign with you, are the entire agreement between us about the Services.</li>
<li>Neither of us is liable for a failure to perform caused by something beyond
our reasonable control, apart from the duty to pay amounts already due.</li>
<li>Nothing here makes us partners, agents or employees of each other.</li>
<li>If any provision is found unenforceable, the rest stays in force.</li>
<li>Our failure to enforce a provision is not a waiver of it.</li>
<li>Notices may be sent to the email address on your account or the one in your
engagement document.</li>
<li>You may not transfer your rights under these Terms without our consent; we
may transfer ours as part of a business transfer.</li>
</ul>

<h2>28. Contact us</h2>
<ul>
<li>Email: <a href="mailto:ruzivoflow@gmail.com">ruzivoflow@gmail.com</a></li>
<li>Phone: <a href="tel:+27658261000">065 826 1000</a></li>
<li>Address: Beach Club, Hermanus, Western Cape, South Africa</li>
</ul>
""".strip().format(updated=LAST_UPDATED)


def _legal_stream():
    return [{
        "type": "legal",
        "id": str(uuid.uuid4()),
        "value": {
            "privacy_policy": PRIVACY_POLICY,
            "terms_of_service": TERMS_OF_SERVICE,
        },
    }]


def forwards_seed_legal(apps, schema_editor):
    HomePage = apps.get_model("home", "HomePage")

    for page in HomePage.objects.all():
        stream = _legal_stream()
        page.legal = stream
        page.save(update_fields=["legal"])

        # The Wagtail editor loads the latest revision, so leaving it alone
        # would restore the previous copy on the next save. Earlier revisions
        # still hold it if it is ever needed.
        revision = page.latest_revision
        if revision is None:
            continue

        # Wagtail stores a revision's StreamField as a JSON string on some
        # versions and as parsed data on others. `hero` is always present, so
        # it is the reliable sample of which shape this revision uses - `legal`
        # itself may be missing on a revision saved before the field existed.
        stored = revision.content.get("legal", revision.content.get("hero"))
        revision.content["legal"] = (
            json.dumps(stream) if isinstance(stored, str) else stream
        )
        revision.save(update_fields=["content"])


def backwards_noop(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ("home", "0028_operational_reporting_positioning"),
    ]

    operations = [
        migrations.RunPython(forwards_seed_legal, backwards_noop),
    ]
